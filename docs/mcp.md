# Dizher MCP server

`dizher-mcp` lets an AI model drive a conversion through the
[Model Context Protocol](https://modelcontextprotocol.io): open an image, look at the result, change
the settings, paint cells' colours, draw pixels over the result, lock finished cells, save the project
and export the screen file. It runs the same pipeline as
the app and writes the same project folder, so what a model did opens in Dizher and can be carried on
by hand.

It is experimental: one conversion at a time, over stdio, on your own machine.

## Installation

Install Dizher as in the [README](../README.md#installation), with the `mcp` extra:

    pip install -e '.[mcp]'

This adds the `mcp` SDK (2.0 or newer) and the `dizher-mcp` command. The app itself does not need
either. To check the server starts, run `dizher-mcp`: it waits silently for a client on stdin, Ctrl+C
stops it.

## Connecting a client

Any MCP client that starts a stdio server works. Give it the command by its full path, since the
client does not run inside your virtual environment: `/path/to/dizher/.venv/bin/dizher-mcp` (the same
as `/path/to/dizher/.venv/bin/python -m dizher.mcp_server`).

Claude Code:

    claude mcp add dizher -- /path/to/dizher/.venv/bin/dizher-mcp

Codex:

    codex mcp add dizher -- /path/to/dizher/.venv/bin/dizher-mcp

Claude Desktop and other clients that take a JSON entry:

    {
      "mcpServers": {
        "dizher": {"command": "/path/to/dizher/.venv/bin/dizher-mcp"}
      }
    }

Start a new session after adding it; the tools appear as `open`, `describe`, `set_params`, `render`,
`cells`, `paint`, `paint_pixels`, `paint_pattern`, `lock_cells`, `save` and `export`.

## Tools

| Tool | What it does |
| --- | --- |
| `open(path)` | Opens an image, with its saved project if there is one, or a project folder. Returns `describe`. |
| `describe()` | The image, the screen mode and cell grid, the palette with its indexes, the counts of painted cells, hand-drawn pixels and locked cells, and every stage's parameters with value, default, range or choices, and help. |
| `set_params(changes)` | Sets parameters, `{"stage": {"param": value}}`. All or nothing: a wrong name or a value out of range changes nothing and says why. |
| `render(view, stage, scale, region, grid)` | A PNG of the conversion, see below. |
| `cells(region)` | Every cell's paper/ink palette indexes as text, painted cells included; a `*` marks a locked cell. |
| `paint(cells, clear)` | Forces cells' pairs: `[row, col, paper, ink]`, `-1` keeping the automatic colour, `[row, col, -1, -1]` un-painting the cell. `clear` drops the painted cells that are not locked first. |
| `paint_pixels(pixels, clear)` | Draws single pixels: `[x, y, bit]`, 0 for the cell's paper, 1 for its ink, -1 giving the pixel back to the halftoner. `clear` drops the drawn pixels outside locked cells first. |
| `paint_pattern(x, y, pattern, width, height, mask)` | Tiles a pattern of pixels over a rectangle, through an optional mask. |
| `lock_cells(cells, locked, region, stage)` | Freezes cells as they are shown, pair and pixels, or releases them. |
| `save()` | Writes the project folder beside the image, the one the app opens for it. |
| `export(path)` | Writes `.scr` (ZX Spectrum) or `.art` (C64 hires) natively, anything else as PNG. A relative path goes into the project's `build` folder. |

Pass absolute paths to `open`: a relative one is resolved from wherever the client started the server.

Cells are addressed as row, column, and pixels as x, y from the top left; both count from zero. A
call is all or nothing: one item off the screen or on a locked cell rejects the whole batch.

### Views

`render` takes a `view`:

* `result`: the converted picture, pixel for pixel.
* `seen`: the result through an eye blur, as it looks from a distance. The one to judge tone and
  colour by.
* `source`: the tuned picture the converter aims at, after framing and the tone stages.
* `pairs`: every cell's two colours, paper in its left half and ink in its right.
* `error`: the result minus the target, around mid grey.

The other arguments:

* `stage`: `optimise` is the final result and takes about 10 s when the optimiser is on; `halftone`
  is the halftoner's bitmap before it, in about half a second, for trying settings.
* `scale`: output pixels per screen pixel, 3 by default. A view may be at most 2048 px on its longer
  side.
* `region`: `[row, col, rows, cols]` in cells, to zoom in. The Spectrum screen is 24 rows by 32
  columns.
* `grid`: draws the cell lines and numbers the rows and columns, for addressing cells in `paint`.

`seen` and `result` mislead in opposite ways, so use both: `seen` at scale 3 flatters fine detail,
and a pixel-exact zoom looks darker than the screen does, as sparse bright dots on black read as a
mid tone.

## Working with it

A conversion usually goes in this order, each step checked with a render:

1. `open` the image and render `source` with `grid`. Set `framing` (`scale`, `shift_x`, `shift_y`, the
   four edges) so the composition sits on the cell grid: a small feature such as an eye is best inside
   one cell or a 2x2 block of them.
2. Tune the picture before conversion with `light`, `levels`, `local`, `contrast`, `color` and
   `detail`, comparing `source` and `seen`. This does most of the work: a dull result usually wants
   exposure, vibrance and contrast, not different conversion settings.
3. Set the conversion: `target` (the mode and the colours a cell may use), `metric`, `select`
   (`surface` cleans up patchy regions), `halftoner`, `halftone`, `optimise`.
4. Render `pairs` with `grid`, zoom `result` and `source` on the same `region`, and `paint` the cells
   whose pair is wrong.
5. Draw what the conversion cannot: outlines, highlights and hatching with `paint_pixels` and
   `paint_pattern`, and `lock_cells` on what is finished.
6. `save`, then `export` the `.scr`.

Painting, in palette indexes from `describe`: on the Spectrum 0 to 7 are black, blue, red, magenta,
green, cyan, yellow and white, and 8 to 15 the same colours bright. A cell's two colours share one
brightness, so a bright ink over a dim paper brightens the paper.

Three things that are easy to get wrong:

* A pair that looks odd often has a reason. Blue with yellow on a pale background desaturates it;
  black with yellow in its place gives a block of solid yellow. Where the picture is lighter than a
  pair's light colour, the pair needs white.
* A pair limits what a cell can show. Red with yellow cannot shade a dark red, so a cell given it
  beside red-and-black neighbours stands out as a flat block.
* A cell on an edge needs the colours of both sides. Given the background's pair, a corner of a black
  beak in it is drawn in the background's darker colour.

### Settings for three kinds of result

As close to the picture as possible: the defaults, the optimiser on. Paint single cells only (stray
hues, a dim cell among bright ones, cells along a silhouette). Whole regions painted with one pair
show as blocks.

Hand-drawn look, flat colour with ordered dithering and checkers:

    {"halftoner": {"halftoner": "Ordered", "matrix": "Bayer 4x4"},
     "halftone": {"dithering": 0.2, "checker": true},
     "optimise": {"enabled": false}}

Each pair then gives solid paper, a checkerboard and solid ink, with a narrow band of ordered dots
between them. Most of a picture lands in the checker level unless the tone is spread first, so raise
`levels.gamma` and `contrast.contrast` until the lit areas go solid. Here regions are painted whole,
with bright colours only so no bright and dim cells meet.

A picture already drawn for the screen, at its size, in its colours, two to a cell, kept pixel for
pixel:

    {"select": {"coherence": 0, "luma_noise": 0.1, "surface": 0},
     "halftone": {"dithering": 0},
     "optimise": {"enabled": false}}

## Drawing on the result

`paint` chooses a cell's two colours; `paint_pixels` and `paint_pattern` choose which of the two each
pixel is. A drawn pixel is a role, not a colour: 0 is the cell's paper and 1 its ink, as `cells` shows
them. Recolour the cell and the stroke takes the new colours. The halftoner and the optimiser leave
drawn pixels alone and work around them.

`paint_pixels` takes `[x, y, bit]` items, -1 giving a pixel back to the halftoner.

`paint_pattern` repeats a tile from the pixel `(x, y)` over `width` by `height`. The pattern is a list
of rows of characters: `0` paper, `1` ink, `.` leaves the pixel as it is, `-` gives it back to the
halftoner. A `mask` of the same size as the rectangle, rows of `0` and `1`, lets the pattern through
only where it has a `1`. Without `width` and `height` the rectangle is the mask's size, or one tile.

`lock_cells` takes `cells` as `[[row, col], ...]` or a `region`, and freezes them as the given `stage`
shows them: the pair and every pixel. A locked cell stays as it is when the settings or the source
change, and refuses painting. Lock with the stage you looked at. `locked: false` releases the cells:
the strokes drawn in them are still there, over the current conversion. The target palette still
applies: with a locked colour disabled the cell shows the nearest pair until it is enabled again.

A checker in a masked shape, two highlights, and the cell locked:

    [["paint", {"cells": [[1, 2, 8, 13]]}],
     ["paint_pattern", {"x": 16, "y": 8, "pattern": ["10", "01"],
                        "mask": ["001100", "011110", "111111", "011110"]}],
     ["paint_pixels", {"pixels": [[18, 9, 1], [19, 9, 1]]}],
     ["render", {"region": [1, 2, 1, 1], "scale": 24, "stage": "halftone"}],
     ["lock_cells", {"cells": [[1, 2]], "stage": "halftone"}],
     ["save", {}]]

## Redrawing the source

The server reads the source file again when it changes on disk. A model that draws the picture itself,
with code or with another program's MCP server, can save over the image and call `render` to see it
converted with the same settings, painted cells and drawn pixels. Locked cells keep what they showed.

## With the app

`save` writes `project.json` in the folder beside the image, named as the image. Opening the image in
Dizher opens that project with the model's settings, painted cells, drawn pixels and locks. The
Overpaint block counts them; its Hide shows the conversion without any of them and its Reset removes
them all. A locked cell ignores the brush; right-click it and choose Unlock cell to release it. The
app has no tool of its own for drawing pixels yet.

The app reads the project when it opens the image and does not follow later changes on disk, and with
autosave on an edit in the app writes over them. Close the image in the app while a model works on it.

## From a shell

`tests/mcp_call.py` starts the server and runs a list of calls, printing text results and saving
images:

    python tests/mcp_call.py out calls.json

where `calls.json` is `[["open", {"path": "/abs/image.png"}], ["render", {"view": "seen"}], ...]`,
or `-` to read it from stdin. All calls of one run share one server; state carries to the next run
through `save` and `open`.
