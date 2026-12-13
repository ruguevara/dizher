"""Screen-space edits shared by the conversion pipeline and its clients.

Bits here refer to the paper and ink the artist sees. Only the boundary with the converter reverses them.
Pixel rows use '.' for automatic pixels and omit trailing dots. A lock saves a cell's colours and packed bitmap
separately so unlocking it restores the editable strokes and automatic pixels underneath.
"""
import numpy as np

from .platforms import Mode


def check_cell(mode: Mode, row: int, col: int) -> None:
    rows, cols = (n // s for n, s in zip(mode.size, mode.cell))
    if not (0 <= row < rows and 0 <= col < cols):
        raise ValueError(f"cell ({row}, {col}) is off the {rows} x {cols} cells of the screen")


def check_unlocked(locked: set, row: int, col: int) -> None:
    if (row, col) in locked:
        raise ValueError(f"cell ({row}, {col}) is locked; unlock it with lock_cells(locked=False) first")


def paint_cells(mode: Mode, overrides: tuple, cells, locked: set, clear=False) -> tuple:
    """Apply a batch to a copy. The last entry for a cell wins; two automatic colours erase it."""
    painted = {o[:2]: o for o in overrides if not clear or o[:2] in locked}
    for cell in cells:
        r, c, *colours = map(int, cell)
        check_cell(mode, r, c)
        check_unlocked(locked, r, c)
        if len(colours) != 2 or not all(-1 <= v < len(mode.palette) for v in colours):
            raise ValueError(f"cell ({r}, {c}): colours {colours} must be -1 or palette indexes 0..{len(mode.palette) - 1}")
        if colours == [-1, -1]:
            painted.pop((r, c), None)
        else:
            painted[r, c] = (r, c, *colours)
    return tuple(sorted(painted.values()))


def pixel_count(rows: tuple[str, ...]) -> int:
    return sum(len(row) - row.count('.') for row in rows)


def paint_pixels(mode: Mode, rows: tuple[str, ...], pixels, locked: set, clear=False) -> tuple[str, ...]:
    """Merge screen (x, y, role) strokes. Keep off-screen edits when switching to a smaller mode."""
    H, W = mode.size
    h, w = mode.cell
    out = [list(row) for row in rows] if not clear or locked else []
    if clear:
        for y, row in enumerate(out):
            for x in range(0, len(row), w):
                if (y // h, x // w) not in locked:
                    row[x:x+w] = '.' * w
    for pixel in pixels:
        if len(pixel) != 3:
            raise ValueError(f"pixel {list(pixel)}: give x, y and 0 for paper, 1 for ink or -1 to erase")
        x, y, bit = map(int, pixel)
        if not (0 <= x < W and 0 <= y < H):
            raise ValueError(f"pixel ({x}, {y}) is outside the {W} x {H} screen")
        if bit not in (-1, 0, 1):
            raise ValueError(f"pixel ({x}, {y}): use 0 for paper, 1 for ink, -1 to erase")
        check_unlocked(locked, y // h, x // w)
        while len(out) <= y:
            out.append([])
        row = out[y]
        row.extend('.' * (x + 1 - len(row)))
        row[x] = '.' if bit == -1 else str(int(bit))
    result = [''.join(row).rstrip('.') for row in out]
    while result and not result[-1]:
        result.pop()
    return tuple(result)


def _check_rows(rows, name, alphabet):
    if not rows or not rows[0] or any(len(row) != len(rows[0]) or set(row) - alphabet for row in rows):
        raise ValueError(f"{name} must be a non-empty rectangle using only {''.join(sorted(alphabet))}")


def pattern_pixels(mode: Mode, x: int, y: int, pattern, width=None, height=None, mask=None):
    """Tile a pattern from its top left, clipping the last tile. A mask covers the destination once."""
    _check_rows(pattern, 'pattern', set('01.-'))
    if mask is not None:
        _check_rows(mask, 'mask', set('01'))
    size = mask if mask is not None else pattern
    width = len(size[0]) if width is None else width
    height = len(size) if height is None else height
    H, W = mode.size
    if not (0 <= x < x + width <= W and 0 <= y < y + height <= H):
        raise ValueError(f"pattern at ({x}, {y}) must fit inside the {W} x {H} screen")
    if mask is not None and (len(mask) != height or len(mask[0]) != width):
        raise ValueError("mask must match the destination width and height")
    for j in range(height):
        row = pattern[j % len(pattern)]
        for i in range(width):
            char = row[i % len(row)]
            if char != '.' and (mask is None or mask[j][i] == '1'):
                yield x + i, y + j, -1 if char == '-' else int(char)


def capture(bitmap: np.ndarray, pairs: np.ndarray, cell: tuple, coords):
    """Yield (row, col, paper, ink, *bytes) for the given cells, most significant bit first."""
    h, w = cell
    for r, c in coords:
        bits = bitmap[r*h:(r+1)*h, c*w:(c+1)*w]
        yield r, c, *map(int, pairs[r, c]), *np.packbits(bits).tolist()


def fixed_pixels(mode: Mode, pixels: tuple[str, ...], locks: tuple) -> np.ndarray:
    """Screen of paper/ink roles, -1 for automatic pixels. Locks take precedence over individual edits."""
    H, W = mode.size
    h, w = mode.cell
    out = np.full(mode.size, -1, dtype=np.int8)
    for y, row in enumerate(pixels[:H]):
        chars = np.frombuffer(row[:W].encode('ascii'), dtype=np.uint8)
        out[y, :len(chars)] = np.where(chars == ord('.'), -1, chars == ord('1'))
    for r, c, _, _, *data in locks:
        if 0 <= r < H // h and 0 <= c < W // w:
            out[r*h:(r+1)*h, c*w:(c+1)*w] = np.unpackbits(np.array(data, np.uint8), count=h*w).reshape(h, w)
    return out
