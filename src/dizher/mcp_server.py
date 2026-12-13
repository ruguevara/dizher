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
automatic pair is wrong, `save` so the user sees it in the Dizher app, `export` a .scr.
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
    """The open conversion: image, mode (platform, size, cell grid), palette, painted cells, and every node's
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
    (`row 5: 0/7 1/6 ...`). region: [row, col, rows, cols] in cells; default all."""
    c = session.cells(region)
    r0, c0 = (region or [0, 0])[:2]
    head = f'columns {c0}-{c0 + c.shape[1] - 1}'
    return '\n'.join([head] + [f'row {r0 + i}: ' + ' '.join(f'{p}/{k}' for p, k in row) for i, row in enumerate(c)])


@tool
def paint(cells: list[list[int]], clear: bool = False) -> int:
    """Force cells' colour pairs: each item [row, col, paper, ink] with palette indexes; -1 keeps the automatic
    colour, [row, col, -1, -1] un-paints the cell. clear=True drops all painted cells first. Returns the number of
    painted cells."""
    return session.paint(cells, clear)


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
