from __future__ import annotations

import numpy as np

Grid = np.ndarray


def to_grid(x) -> Grid:
    return np.array(x, dtype=int)


def grid_shape(grid: Grid) -> tuple[int, int]:
    return tuple(grid.shape)


def unique_colors(grid: Grid) -> list[int]:
    return sorted(int(c) for c in np.unique(grid))


def color_mask(grid: Grid, color: int) -> Grid:
    return (grid == color).astype(int)


def nonzero_mask(grid: Grid) -> Grid:
    return (grid != 0).astype(int)


def bounding_box_of_mask(mask: Grid) -> tuple[int, int, int, int] | None:
    ys, xs = np.where(mask > 0)
    if len(ys) == 0:
        return None
    return int(ys.min()), int(ys.max()), int(xs.min()), int(xs.max())


def crop_to_bbox(grid: Grid, bbox: tuple[int, int, int, int]) -> Grid:
    y0, y1, x0, x1 = bbox
    return grid[y0 : y1 + 1, x0 : x1 + 1]


def paste(src: Grid, dst: Grid, top: int, left: int) -> Grid:
    out = dst.copy()
    h, w = src.shape
    out[top : top + h, left : left + w] = src
    return out


def hflip(grid: Grid) -> Grid:
    return np.fliplr(grid)


def vflip(grid: Grid) -> Grid:
    return np.flipud(grid)


def rotate90(grid: Grid, k: int = 1) -> Grid:
    return np.rot90(grid, k=k)


def same_shape(a: Grid, b: Grid) -> bool:
    return a.shape == b.shape