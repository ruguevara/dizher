"""A conversion held between calls, with no UI: what an automation layer (the MCP server) drives. Stages run
synchronously through mokit's evaluate, the memo kept so an edit reruns only what it changed."""
from dataclasses import fields, replace
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from mokit.graph import Digests, Graph, Memo, Op, evaluate
from mokit.paths import exists
from mokit.project import PROJECT_FILE, create_project, load_project, params_from_json, params_to_json, save_project

from . import ops, painting
from .ui.app import merged, project_folder
from .ui.views import error_view, pairs_view, seen_view

VIEWS = ('result', 'seen', 'source', 'pairs', 'error')
STAGES = ('optimise', 'halftone')
MAX_SIDE = 2048    # px of a rendered view
RECENT = 5         # graphs whose stage results stay in RAM (a prepared Converter is ~100 MB)
MARGIN = (28, 20)  # the grid's left and top margins, px
SHOWN_META = ('min', 'max', 'step', 'choices', 'help')


def _check(valid, name, what):
    if name not in valid:
        raise ValueError(f"unknown {what} {name!r}, one of {', '.join(map(str, valid))}")


class Session:
    """One open image's graph, memo and project folder."""

    def __init__(self) -> None:
        self.graph: Graph = ops.make_graph()
        self.folder: Optional[Path] = None
        self.view: dict = {}
        self.memo, self.digests, self._recent = Memo(), Digests(), []

    def open(self, path) -> None:
        """An image (its sidecar project when there is one) or a project folder."""
        path = Path(path)
        if not exists(path):
            raise FileNotFoundError(f"no such file or folder: {path}")
        if exists(path / PROJECT_FILE):
            project = load_project(path)
            graph, folder, view = merged(project.graph), project.folder, project.view
        else:
            image = path.resolve()
            folder, view = project_folder(image), {}
            if exists(folder / PROJECT_FILE):
                project = load_project(folder)
                graph, view = merged(project.graph), project.view
            else:
                graph = ops.make_graph()
                graph = graph.with_params('source', type(graph['source'].params)(path=image))
        self.graph, self.folder, self.view = graph, folder, view
        self.memo, self.digests, self._recent = Memo(), Digests(), []

    def _opened(self) -> None:
        if self.folder is None:
            raise ValueError('open an image first')

    def _eval(self, node: str):
        """A node's result for the current graph; the RAM keeps the last RECENT graphs' results."""
        self._opened()
        self.digests.refresh()
        result = evaluate(self.graph, node, self.memo, digests=self.digests)
        cache = {}
        keys = tuple(self.graph.key(nid, self.digests, cache) for nid in self.graph.order())
        self._recent = [k for k in self._recent if k != keys][-(RECENT - 1):] + [keys]
        self.memo.forget_ram(keep={k for graph_keys in self._recent for k in graph_keys})
        return result

    def _mode(self):
        return self._eval('target')

    def describe(self) -> dict:
        """The image, project, screen mode, palette, painted cell count and every stage's params with their meta.
        saved: the project's project.json exists (not that it equals the current graph)."""
        mode = self._mode()
        H, W = mode.size
        h, w = mode.cell
        nodes = {}
        for nid, label, op, _ in ops.PIPELINE:
            params = self.graph[nid].params
            if nid == 'overpaint' or params is None:
                continue
            values, defaults = params_to_json(params, None), params_to_json(type(params)(), None)
            nodes[nid] = {'label': label, 'doc': Op.resolve(op).fn.__doc__, 'params': {
                f.name: {'value': values[f.name], 'default': defaults[f.name],
                         **{k: list(v) if k == 'choices' else v for k, v in f.metadata.items() if k in SHOWN_META}}
                for f in fields(params)}}
        return {'image': str(self.graph['source'].params.path), 'project': str(self.folder),
                'saved': exists(self.folder / PROJECT_FILE),
                'mode': {'name': mode.name, 'size': [H, W], 'cell': [h, w], 'cells': [H // h, W // w]},
                'palette': [{'index': i, 'name': mode.palette.name(i), 'rgb': [int(v) for v in mode.palette[i]],
                             'enabled': i in mode.palette.enabled} for i in range(len(mode.palette))],
                'painted': len(self._paint.overrides), 'painted_pixels': painting.pixel_count(self._paint.pixels),
                'locked': len(self._paint.locks), 'nodes': nodes}

    def set_params(self, changes: dict) -> dict:
        """{node: {param: value}} set, all or nothing; returns what was set, as stored."""
        self._opened()
        graph, done = self.graph, {}
        for nid, new in changes.items():
            if nid == 'overpaint':
                raise ValueError("use paint, paint_pixels, paint_pattern or lock_cells for overpaint")
            _check([n for n, *_ in ops.PIPELINE if graph[n].params is not None], nid, 'node')
            params = graph[nid].params
            for k in new:
                _check([f.name for f in fields(params)], k, f'param of {nid}')
            diagnostics = []
            merged_params = params_from_json(type(params), {**params_to_json(params, None), **new}, None, diagnostics,
                                             nid)
            if diagnostics:
                raise ValueError('; '.join(diagnostics))
            for f in fields(params):
                if f.name not in new:
                    continue
                value, meta = getattr(merged_params, f.name), f.metadata
                if isinstance(value, (int, float)) and not isinstance(value, bool) and not (
                        meta.get('min', value) <= value <= meta.get('max', value)):
                    raise ValueError(f"{nid}.{f.name}={value} is outside {meta.get('min')}..{meta.get('max')}")
                if 'choices' in meta and value not in meta['choices']:
                    raise ValueError(f"{nid}.{f.name}={value!r} is not one of {', '.join(map(str, meta['choices']))}")
            graph = graph.with_params(nid, merged_params)
            done[nid] = {k: v for k, v in params_to_json(merged_params, None).items() if k in new}
        if 'target' in done:   # its op is cheap and the only one that rejects values it was given
            try:
                Op.resolve(graph['target'].op)([], graph['target'].params)
            except ValueError as e:
                raise ValueError(f"target: {e}")
        self.graph = graph
        return done

    def _region(self, region):
        """(row0, col0, row1, col1) of a region (row, col, rows, cols) in cells, the whole screen for None."""
        H, W = self._mode().size
        h, w = self._mode().cell
        rows, cols = H // h, W // w
        if region is None:
            return 0, 0, rows, cols
        r, c, nr, nc = map(int, region)
        if not (0 <= r < r + nr <= rows and 0 <= c < c + nc <= cols):
            raise ValueError(f"region {tuple(region)} does not fit the {rows} x {cols} cells of the screen")
        return r, c, r + nr, c + nc

    @property
    def _paint(self):
        return self.graph['overpaint'].params

    @property
    def locked_cells(self):
        return {lock[:2] for lock in self._paint.locks}

    def _painted_field(self, conv):
        return ops.painted_field(self._paint.overrides, conv.best_attr_indexes.shape, self._paint.locks)

    def cells(self, region=None) -> np.ndarray:
        """(R, C, 2) each cell's (paper, ink) palette indexes as shown."""
        r0, c0, r1, c1 = self._region(region)
        conv = self._eval('overpaint')
        shown = ops.shown_pairs(conv, self._painted_field(conv))
        return shown[r0:r1, c0:c1]

    def render(self, view='result', stage='optimise', scale=3, region=None, grid=False) -> np.ndarray:
        """A view of the conversion as (h, w, 3) uint8 RGB: stage's converter for result, seen and error;
        region (row, col, rows, cols) in cells; grid adds cell lines and row and column numbers in margins."""
        self._opened()
        _check(VIEWS, view, 'view')
        _check(STAGES, stage, 'stage')
        scale = int(scale)
        if scale < 1:
            raise ValueError("scale must be at least 1")
        r0, c0, r1, c1 = self._region(region)
        h, w = self._mode().cell
        if max((r1 - r0) * h, (c1 - c0) * w) * scale > MAX_SIDE:
            raise ValueError(f"the view would be over {MAX_SIDE} px: lower scale or pass a region")
        if view == 'pairs':
            conv = self._eval('overpaint')
            image = pairs_view(conv, self.cells((r0, c0, r1 - r0, c1 - c0)))
        else:
            conv = self._eval(stage) if view != 'source' else None
            image = self._eval(ops.TUNED) if view == 'source' else error_view(conv) if view == 'error' \
                else conv.dithered_result
            image = image[r0 * h:r1 * h, c0 * w:c1 * w]
        if view == 'seen':
            image = seen_view(image, scale, conv.gamma)
        else:
            image = np.repeat(np.repeat(image, scale, axis=0), scale, axis=1)
        out = (image.clip(0, 1) * 255).round().astype(np.uint8)
        return _gridded(out, (r0, c0), (h * scale, w * scale)) if grid else out

    def paint(self, cells, clear=False) -> int:
        """Merge (row, col, paper, ink) cells into the overpaint: -1 keeps a role's automatic colour, (row, col, -1, -1)
        un-paints. clear drops unlocked overrides first. Returns the painted cell count."""
        overrides = painting.paint_cells(self._mode(), self._paint.overrides, cells, self.locked_cells, clear)
        self.graph = self.graph.with_params('overpaint', replace(self._paint, overrides=overrides))
        return len(overrides)

    def paint_pixels(self, pixels, clear=False) -> int:
        """Set (x, y, role) strokes in the displayed pair order. Return the number of manual pixels."""
        rows = painting.paint_pixels(self._mode(), self._paint.pixels, pixels, self.locked_cells, clear)
        self.graph = self.graph.with_params('overpaint', replace(self._paint, pixels=rows))
        return painting.pixel_count(rows)

    def paint_pattern(self, x, y, pattern, width=None, height=None, mask=None) -> int:
        """Tile a masked pattern as a single batch of pixel edits."""
        return self.paint_pixels(painting.pattern_pixels(self._mode(), x, y, pattern, width, height, mask))

    def lock_cells(self, cells=None, locked=True, region=None, stage='optimise') -> int:
        """Freeze the colours and bits shown at stage, or release them. Existing locks are never recaptured."""
        mode = self._mode()
        _check(STAGES, stage, 'stage')
        if (cells is None) == (region is None):
            raise ValueError('pass either cells or region')
        if region is not None:
            r0, c0, r1, c1 = self._region(region)
            cells = [(r, c) for r in range(r0, r1) for c in range(c0, c1)]
        coords = set()
        for r, c in cells:
            painting.check_cell(mode, r, c)
            coords.add((r, c))
        locks = {lock[:2]: lock for lock in self._paint.locks}
        if locked:
            new = coords - locks.keys()
            if new:
                conv = self._eval(stage)
                field = self._painted_field(conv)
                bits, pairs = ops.shown_bitmap(conv, field), ops.shown_pairs(conv, field)
                for lock in painting.capture(bits, pairs, mode.cell, new):
                    locks[lock[:2]] = lock
        else:
            for coord in coords:
                locks.pop(coord, None)
        self.graph = self.graph.with_params('overpaint', replace(self._paint, locks=tuple(sorted(locks.values()))))
        return len(locks)

    def save(self) -> Path:
        """The project into its folder, as the UI opens it."""
        self._opened()
        if exists(self.folder / PROJECT_FILE):
            save_project(self.folder, self.graph, self.view)
        else:
            create_project(self.folder, self.graph, self.view)
        return self.folder

    def export(self, path) -> Path:
        """The result of Optimise written by its extension (.scr, .art natively); a relative path goes in build/."""
        self._opened()
        path = Path(path)
        if not path.is_absolute():
            path = self.folder / 'build' / path
        conv = self._eval('optimise')
        path.parent.mkdir(parents=True, exist_ok=True)
        conv.save(str(path))
        return path.absolute()


def _gridded(img: np.ndarray, origin, cell) -> np.ndarray:
    """img with 1 px lines at its cell boundaries, and margins numbering the rows and columns from origin."""
    img = img.copy()
    ch, cw = cell
    for y in range(0, img.shape[0], ch):
        img[y] = (img[y] // 2 + 64)
    for x in range(0, img.shape[1], cw):
        img[:, x] = (img[:, x] // 2 + 64)
    left, top = MARGIN
    out = np.full((img.shape[0] + top, img.shape[1] + left, 3), 24, np.uint8)
    out[top:, left:] = img
    step = 1 if min(ch, cw) >= 16 else 4
    font = cv2.FONT_HERSHEY_SIMPLEX
    for i in range(0, img.shape[0] // ch):
        if (origin[0] + i) % step == 0:
            cv2.putText(out, str(origin[0] + i), (2, top + i * ch + ch // 2 + 4), font, 0.4, (230, 230, 230), 1)
    for j in range(0, img.shape[1] // cw):
        if (origin[1] + j) % step == 0:
            cv2.putText(out, str(origin[1] + j), (left + j * cw + 2, top - 6), font, 0.4, (230, 230, 230), 1)
    return out
