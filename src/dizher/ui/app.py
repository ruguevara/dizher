"""Pipeline host, AmaZX's ConverterApp cut down to a fixed linear graph: the mokit Graph of ops.PIPELINE, a memo
of stage results and one worker thread running the next stale stage. No imgui here; window.py polls update()
every frame and draws from it."""
import itertools
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from typing import Optional

from mokit.graph import MISSING, Digests, GraphError, Memo, ready_steps, run_step
from mokit import project
from mokit.paths import exists
from mokit.project import Unresolved

from .. import ops

DEBOUNCE = 0.3   # s from the last edit to the next start, so a dragged slider does not restart a stage every frame
HISTORY = 200    # undo steps kept
CACHED = 5       # graphs on each side of the current one in the history whose results stay in RAM: undo shows them at once
WATCH = 0.5      # s between re-stats of the source files: an image saved over in an editor reconverts


def project_folder(image) -> Path:
    """The image's project, as a sidecar: the folder beside it named as the image, or "<name> 2", "<name> 3"... when
    that one is taken by anything but this image's project. It may not exist yet. On Windows the name has no trailing
    spaces and dots, which Windows drops from a folder's name: "sunset .png" made "sunset", then wrote into "sunset "."""
    image = Path(image).resolve()
    stem = (image.stem.rstrip(' .') if sys.platform == 'win32' else image.stem) or image.name
    for n in itertools.count(1):
        folder = image.with_name(stem if n == 1 else f'{stem} {n}')
        if not exists(folder):   # past MAX_PATH on Windows too
            return folder
        try:
            if Path(project.load_project(folder).graph['source'].params.path).resolve() == image:
                return folder
        except (OSError, ValueError, KeyError, AttributeError, GraphError):   # not a project, or not readable
            pass


class Cancelled(Exception):
    pass


class Job:
    """One running stage; it is also the op's mokit progress, whose calls are the cancel points."""

    def __init__(self, node_id: str, key: tuple) -> None:
        self.node_id, self.key = node_id, key
        self.cancel = threading.Event()
        self.started = time.monotonic()
        self.text = ''
        self.image = None     # latest preview the op sent (progress.report_progress): a Converter.snapshot
        self.future = None

    def __call__(self, fraction, text) -> None:
        if self.cancel.is_set():
            raise Cancelled()
        if text:
            self.text = text

    def preview(self, image) -> None:
        self.image = image


def unpainted(graph):
    """Hide all manual edits, including pixel strokes and locks, without changing the saved graph."""
    params = graph['overpaint'].params
    empty = type(params)()
    return graph.with_params('overpaint', empty) if params != empty else graph


def merged(graph):
    """The params of a saved graph on the current pipeline: a node it lacks keeps its defaults, one the pipeline lacks
    or has with another op is dropped, so a project or snapshot from before a stage was added or removed still opens;
    a matrix under an old name takes its new one."""
    g = ops.make_graph()
    for nid, node in graph.nodes:
        if nid in g and node.op == g[nid].op and not isinstance(node.params, Unresolved):
            g = g.with_params(nid, node.params)
    return ops.renamed(g)


class Pipeline:
    def __init__(self) -> None:
        self.graph = ops.make_graph()
        self.unpainted = False    # a view (Overpaint's Hide): the stages run without the painted cells, kept in graph
        self.memo = Memo()
        self.digests = Digests()
        self.errors = {}          # node id -> message of its failed run; cleared by the next edit
        self.past, self.future = [], []   # graphs undo and redo go to, the nearest last
        self._held = False        # the last edit came from a widget still held: the next one folds into its step
        self._latest = {}         # node id -> its last finished result, shown while an edit recomputes it
        self.job: Optional[Job] = None
        self.cancelled = False    # a user cancel holds everything until the next edit
        self._deadline = 0.0
        self._watched = 0.0       # monotonic time of the last source re-stat
        # ponytail: one thread and the GIL; the pair sweeps are Python loops that may stutter the UI, a process pool if so
        self._executor = ThreadPoolExecutor(1)
        self._sync()

    @property
    def running(self):
        """The graph the stages run and the previews show: the edited one, without its painted cells while unpainted."""
        return unpainted(self.graph) if self.unpainted else self.graph

    def _sync(self) -> None:
        cache, g = {}, self.running
        self.keys = {nid: g.key(nid, self.digests, cache) for nid in g.order()}
        if self.job is not None and self.job.key != self.keys[self.job.node_id]:
            self.job.cancel.set()   # its result is stale

    # ----- commands --------------------------------------------------------------------------------

    def set_params(self, node_id: str, params, held: bool = False) -> None:
        self.set_graph(self.graph.with_params(node_id, params), held)

    def set_graph(self, graph, held: bool = False) -> None:
        """An edit, one undo step. held: made by a widget still held (a dragged slider, a typed field), so the edits
        until release() fold into one step."""
        if graph != self.graph:
            if not self._held:
                self.past = (self.past + [self.graph])[-HISTORY:]
            self.future.clear()
            self._held = held   # not on a no-op: a press that moves nothing yet must not fold into the last step
            if self.past and graph == self.past[-1]:   # held edits back where they started (a reset at the default)
                self.past.pop()
                self._held = False
        self._apply(graph)

    def set_unpainted(self, on: bool) -> None:
        """Show the conversion without the painted cells, or with them again: a view, not an edit, so no undo step and
        nothing unsaved; the other one's results stay in RAM, so switching back shows them at once."""
        if on != self.unpainted:
            self.unpainted = on
            self.errors, self.cancelled = {}, False
            self._sync()

    def release(self) -> None:
        """No widget holds the edit any more: the next one is a new step."""
        self._held = False

    def undo(self) -> None:
        self._held = False   # the next edit is a step of its own
        if self.past:
            self.future.append(self.graph)
            self._apply(self.past.pop())

    def redo(self) -> None:
        self._held = False
        if self.future:
            self.past.append(self.graph)
            self._apply(self.future.pop())

    def _apply(self, graph) -> None:
        if graph['overpaint'].params != self.graph['overpaint'].params:
            self.unpainted = False   # cells being painted, undone or cleared are shown
        self.graph = graph
        self.errors, self.cancelled = {}, False
        self._deadline = time.monotonic() + DEBOUNCE
        self._sync()

    def open(self, path) -> None:
        """A new document: the image with default params, nothing shown from before, no history."""
        g = ops.make_graph()
        self.restore(g.with_params('source', replace(g['source'].params, path=Path(path))))
        self._latest.clear()

    def restore(self, graph) -> None:
        """A saved graph as a new document (merged): the history starts over."""
        self.past, self.future, self._held = [], [], False
        self.unpainted = False
        self._apply(merged(graph))

    def cancel(self) -> None:
        if self.job is not None:
            self.job.cancel.set()
            self.cancelled = True

    def close(self) -> None:
        self.cancel()
        self._executor.shutdown(wait=False, cancel_futures=True)

    # ----- reads -----------------------------------------------------------------------------------

    def result(self, node_id: str):
        value = self.memo.get(self.keys[node_id])
        return None if value is MISSING else value

    def shown(self, node_id: str):
        """The current result, else the last finished one: what to display while the node recomputes."""
        value = self.result(node_id)
        if value is None:
            return self._latest.get(node_id)
        self._latest[node_id] = value   # a memo hit finishes no job: without this an edit would show an older result
        return value

    def status(self, node_id: str) -> str:
        if self.job is not None and self.job.node_id == node_id:
            return 'running'
        if node_id in self.errors:
            return 'error'
        return 'done' if self.keys[node_id] in self.memo else 'stale'

    @property
    def busy(self) -> bool:
        return self.job is not None or time.monotonic() < self._deadline

    # ----- scheduling ------------------------------------------------------------------------------

    def update(self) -> None:
        now = time.monotonic()
        if now - self._watched >= WATCH:
            self._watched = now
            if self.digests.refresh():   # a source file changed on disk: an edit without an undo step
                self._apply(self.graph)
        job = self.job
        if job is not None and job.future.done():
            self.job = None
            if job.key == self.keys[job.node_id]:
                try:
                    self._latest[job.node_id] = job.future.result()
                except Cancelled:
                    pass
                except Exception as e:
                    self.errors[job.node_id] = str(e) if isinstance(e, (ValueError, FileNotFoundError)) else f'{type(e).__name__}: {e}'
            self.memo.forget_ram(keep=self._kept())
        if self.job is None and not self.cancelled and time.monotonic() >= self._deadline:
            self._start_next()

    def _kept(self) -> set:
        """Keys of the current graph's results, with and without its painted cells, and of the nearest ones in the
        history."""
        kept = set(self.keys.values())
        for g in [self.graph, unpainted(self.graph)] + self.past[-CACHED:] + self.future[-CACHED:]:
            cache = {}
            kept.update(g.key(nid, self.digests, cache) for nid in g.order())
        return kept

    def _start_next(self) -> None:
        g = self.running
        nodes = [n for n in g.ids() if n not in self.errors]
        try:
            steps = ready_steps(g, self.keys, self.memo, nodes)
        except GraphError as e:
            self.errors[e.node] = str(e)
            return
        steps = [s for s in steps if not (s[0] == 'source' and g['source'].params.path is None)]
        if not steps:
            return
        node_id, op, inputs = steps[0]
        job = self.job = Job(node_id, self.keys[node_id])
        job.future = self._executor.submit(run_step, op, job.key, tuple(inputs), g[node_id].params, self.memo, job)
