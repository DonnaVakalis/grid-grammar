from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

from gg.grids import (
    Grid,
    bounding_box_of_mask,
    crop_to_bbox,
    hflip,
    nonzero_mask,
    rotate90,
    vflip,
)
from gg.objects import extract_objects


@dataclass(frozen=True)
class Primitive:
    name: str
    fn: Callable[[Grid], Grid]

    def __call__(self, grid: Grid) -> Grid:
        return self.fn(grid)


def identity(grid: Grid) -> Grid:
    return grid.copy()


def crop_nonzero(grid: Grid) -> Grid:
    bbox = bounding_box_of_mask(nonzero_mask(grid))
    if bbox is None:
        return grid.copy()
    return crop_to_bbox(grid, bbox)


def flip_h(grid: Grid) -> Grid:
    return hflip(grid)


def flip_v(grid: Grid) -> Grid:
    return vflip(grid)


def rot90(grid: Grid) -> Grid:
    return rotate90(grid, 1)


def rot180(grid: Grid) -> Grid:
    return rotate90(grid, 2)


def extract_largest_object(grid: Grid) -> Grid:
    objects = extract_objects(grid, background=0)
    if not objects:
        return grid.copy()

    obj = max(objects, key=lambda o: o.size)
    y0, y1, x0, x1 = obj.bbox
    out = np.zeros((y1 - y0 + 1, x1 - x0 + 1), dtype=int)
    for y, x in obj.pixels:
        out[y - y0, x - x0] = obj.color
    return out


def fill_bbox_nonzero(grid: Grid) -> Grid:
    bbox = bounding_box_of_mask(nonzero_mask(grid))
    if bbox is None:
        return grid.copy()
    y0, y1, x0, x1 = bbox
    out = np.zeros_like(grid)
    color = int(grid[grid != 0][0]) if np.any(grid != 0) else 1
    out[y0 : y1 + 1, x0 : x1 + 1] = color
    return out


PRIMITIVES: list[Primitive] = [
    Primitive("identity", identity),
    Primitive("crop_nonzero", crop_nonzero),
    Primitive("flip_h", flip_h),
    Primitive("flip_v", flip_v),
    Primitive("rot90", rot90),
    Primitive("rot180", rot180),
    Primitive("extract_largest_object", extract_largest_object),
    Primitive("fill_bbox_nonzero", fill_bbox_nonzero),
]
