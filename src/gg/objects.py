from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ArcObject:
    color: int
    pixels: tuple[tuple[int, int], ...]

    @property
    def size(self) -> int:
        return len(self.pixels)

    @property
    def bbox(self) -> tuple[int, int, int, int]:
        ys = [y for y, _ in self.pixels]
        xs = [x for _, x in self.pixels]
        return min(ys), max(ys), min(xs), max(xs)

    @property
    def shape_relative(self) -> tuple[tuple[int, int], ...]:
        y0, _, x0, _ = self.bbox
        return tuple(sorted((y - y0, x - x0) for y, x in self.pixels))


def neighbors4(y: int, x: int) -> list[tuple[int, int]]:
    return [(y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)]


def extract_objects(grid: np.ndarray, background: int | None = 0) -> list[ArcObject]:
    h, w = grid.shape
    visited = np.zeros((h, w), dtype=bool)
    objects: list[ArcObject] = []

    for y in range(h):
        for x in range(w):
            if visited[y, x]:
                continue

            color = int(grid[y, x])
            visited[y, x] = True

            if background is not None and color == background:
                continue

            stack = [(y, x)]
            pixels: list[tuple[int, int]] = []

            while stack:
                cy, cx = stack.pop()
                pixels.append((cy, cx))
                for ny, nx in neighbors4(cy, cx):
                    if 0 <= ny < h and 0 <= nx < w and not visited[ny, nx]:
                        if int(grid[ny, nx]) == color:
                            visited[ny, nx] = True
                            stack.append((ny, nx))

            objects.append(ArcObject(color=color, pixels=tuple(sorted(pixels))))

    return objects