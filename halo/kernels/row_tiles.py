"""Row-aligned tiles for elementwise Triton kernels over rows of any stride: a program takes ``ROW_TILE_ROWS`` rows by
one ``ROW_TILE_CHUNK`` of columns. Where the width is a whole number of chunks and every row stride a multiple of 8
elements, the tile is aligned: it masks rows only and tells Triton each row starts on a multiple of 8 elements, so
loads and stores vectorize. Otherwise it masks both edges. The geometry moves no value: each element's arithmetic is
the kernel's own."""

from __future__ import annotations

import triton
import triton.language as tl

ROW_TILE_ROWS = 8
# Columns per program, a power of two as ``tl.arange`` takes; a width that is a multiple of it takes the aligned tile.
ROW_TILE_CHUNK = 128


def is_row_tile_aligned(width: int, *strides: int) -> bool:
    """Whether rows of ``width`` at these row strides (in elements) take the aligned tile."""
    return width % ROW_TILE_CHUNK == 0 and all(stride % 8 == 0 for stride in strides)


def resolve_row_tiles(n_rows: int, width: int, *strides: int) -> tuple[tuple[int], dict[str, int | bool]]:
    """The flat grid over ``n_rows`` rows of ``width``, column chunks fastest, and the tile constexprs a kernel taking
    :func:`row_tile` is launched with; ``strides`` are every row stride the kernel indexes, in elements."""
    grid = (triton.cdiv(n_rows, ROW_TILE_ROWS) * triton.cdiv(width, ROW_TILE_CHUNK),)
    return grid, {"ROWS": ROW_TILE_ROWS, "CHUNK": ROW_TILE_CHUNK, "ALIGNED": is_row_tile_aligned(width, *strides)}


@triton.jit
def row_tile(n_rows, width, ROWS: tl.constexpr, CHUNK: tl.constexpr, ALIGNED: tl.constexpr):
    """The program's rows (int64), its columns, and its ``[ROWS, CHUNK]`` element mask."""
    pid = tl.program_id(0)
    chunks = tl.cdiv(width, CHUNK)
    rows = (pid // chunks).to(tl.int64) * ROWS + tl.arange(0, ROWS)
    cols = (pid % chunks) * CHUNK + tl.arange(0, CHUNK)
    if ALIGNED:
        cols = tl.max_contiguous(tl.multiple_of(cols, CHUNK), CHUNK)
        valid = tl.broadcast_to((rows < n_rows)[:, None], (ROWS, CHUNK))
    else:
        valid = (rows < n_rows)[:, None] & (cols < width)[None, :]
    return rows, cols, valid


@triton.jit
def row_tile_offsets(rows, cols, stride, ALIGNED: tl.constexpr):
    """The tile's ``[ROWS, CHUNK]`` element offsets in rows of ``stride``, each row's start a multiple of 8 when
    aligned."""
    starts = rows * stride
    if ALIGNED:
        starts = tl.multiple_of(starts, 8)
    return starts[:, None] + cols[None, :]
