"""MCP stdio server: drive one Dizher conversion from an agent (python -m dizher.mcp_server)."""
import functools

import cv2
from mcp.server.mcpserver import Image, MCPServer
from mcp.server.mcpserver.exceptions import ToolError

from dizher.headless import Session

INSTRUCTIONS = """\
Dizher converts an image for the ZX Spectrum / C64: one paper+ink colour pair per 8x8 attribute cell, then halftoning.
Loop: `open` an image, `render` 'source' and 'seen' and compare them, change parameters with `set_params` (ranges and
help come from `describe`; the tone nodes framing/light/levels/local/contrast/color/detail shape the picture before
conversion, the nodes metric/select/halftoner/halftone/optimise shape the conversion), `paint` the cells whose
automatic pair is wrong. Use `cells` to see paper/ink, `paint_pixels` for outlines and `paint_pattern` for masked
hatching. Pixel coordinates are x,y from the top left. Cell coordinates are row,column. Both start at zero.
Use stage='halftone' for quick iterations, `lock_cells` to freeze finished areas, `save` to keep edits in the
Dizher project and `export` for the final screen.
The source image file is re-read when it changes on disk, so redrawing or retouching it in any tool and calling
`render` again reconverts it. For a picture already drawn at 256x192 with two colours per cell use select.coherence 0,
select.luma_noise 0.1, halftone.dithering 0, optimise.enabled false to keep it pixel for pixel."""

mcp = MCPServer('dizher', instructions=INSTRUCTIONS)
session = Session()


def tool(fn):
    """Register fn as a tool; a ValueError / FileNotFoundError reaches the client as the tool's error message."""
    @functools.wraps(fn)
    def run(*args, **kwargs):
        try:
            return fn(*args, **kwargs)
        except (ValueError, FileNotFoundError) as e:
            raise ToolError(str(e)) from e
    return mcp.tool()(run)


@tool
def open(path: str) -> dict:
    """Open an image file (its saved project is loaded if there is one) or a project folder; returns `describe`."""
    session.open(path)
    return session.describe()


@tool
def describe() -> dict:
    """The open conversion: image, mode, palette, counts of painted cells, manual pixels and locks, and every node's
    parameters with value, default, range or choices, and help."""
    return session.describe()


@tool
def set_params(changes: dict) -> dict:
    """Set parameters, `{node: {param: value}}` (names and ranges from `describe`). All or nothing: an invalid
    name or value raises and changes nothing. Returns what was set."""
    return session.set_params(changes)


@tool
def render(view: str = 'result', stage: str = 'optimise', scale: int = 3, region: list[int] | None = None,
           grid: bool = False) -> Image:
    """Render a PNG. view: 'result' the converted picture, pixel-exact; 'seen' the result through an eye blur, the
    one to judge quality by; 'source' the tuned picture the converter aims at; 'pairs' each cell's paper (left half)
    and ink (right half); 'error' result minus target around mid grey. stage: 'halftone' is a fast preview without
    the ~10 s optimiser, 'optimise' the final. scale: output pixels per picture pixel. region: [row, col, rows, cols]
    in 8x8 cells (the Spectrum screen is 24 rows x 32 columns); default the whole picture. grid=True draws cell lines
    and row/column numbers, for addressing cells in `paint`."""
    rgb = session.render(view, stage, scale, region, grid)
    return Image(data=cv2.imencode('.png', rgb[..., ::-1])[1].tobytes(), format='png')


@tool
def cells(region: list[int] | None = None) -> str:
    """Each cell's paper/ink palette indexes as shown, painted cells included: text, one line per cell row
    (`row 5: 0/7 1/6* ...`). A * marks a locked cell. region: [row, col, rows, cols] in cells; default all."""
    c = session.cells(region)
    r0, c0 = (region or [0, 0])[:2]
    head = f'columns {c0}-{c0 + c.shape[1] - 1}'
    locked = session.locked_cells
    lines = [head]
    for r, row in enumerate(c, r0):
        pairs = (f'{p}/{k}' + ('*' if (r, col) in locked else '') for col, (p, k) in enumerate(row, c0))
        lines.append(f'row {r}: ' + ' '.join(pairs))
    return '\n'.join(lines)


@tool
def paint(cells: list[list[int]], clear: bool = False) -> int:
    """Force cells' colour pairs: each item [row, col, paper, ink] with palette indexes; -1 keeps the automatic
    colour, [row, col, -1, -1] un-paints the cell. clear=True drops unlocked colour edits first. Returns the number of
    painted cells."""
    return session.paint(cells, clear)


@tool
def paint_pixels(pixels: list[list[int]], clear: bool = False) -> int:
    """Draw [x, y, bit] pixels in screen coordinates, top left (0, 0). Use 0 for paper, 1 for ink as shown by
    cells(), -1 to restore automatic halftoning. Use paint to change colours. clear=True removes unlocked pixel
    edits before drawing. Locked cells reject the whole batch. Returns the total manual pixel count."""
    return session.paint_pixels(pixels, clear)


@tool
def paint_pattern(x: int, y: int, pattern: list[str], width: int | None = None, height: int | None = None,
                  mask: list[str] | None = None) -> int:
    """Tile rows of '0' paper, '1' ink, '.' transparent, '-' restore automatic, starting at screen pixel (x,y).
    E.g. pattern=["10","01"], width=16, height=8. Optional mask rows cover the destination once: '1' draws,
    '0' skips. Size defaults to the mask's or one tile. Returns the total manual pixel count."""
    return session.paint_pattern(x, y, pattern, width, height, mask)


@tool
def lock_cells(cells: list[list[int]] | None = None, locked: bool = True, region: list[int] | None = None,
               stage: str = 'optimise') -> int:
    """Freeze the current pair and bitmap against reconversion within the target palette. Pass cells=[[row,col], ...] or
    region=[row,col,rows,cols]. stage='optimise' captures the final, 'halftone' the fast preview. Locked cells
    reject painting. locked=False releases them, revealing the editable strokes over the current conversion.
    Returns the total locked cell count."""
    return session.lock_cells(cells, locked, region, stage)


@tool
def save() -> str:
    """Write the project folder the Dizher app opens for this image; returns its path."""
    return str(session.save())


@tool
def export(path: str) -> str:
    """Write the result to a file: .scr (ZX Spectrum) or .art (C64 hires) native, anything else PNG. A relative path
    goes into the project's build folder. Returns the written path."""
    return str(session.export(path))


def main():
    mcp.run('stdio')


if __name__ == '__main__':
    main()
