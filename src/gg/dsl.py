from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from gg.primitives import Primitive

Grid = np.ndarray


@dataclass(frozen=True)
class Program:
    steps: tuple[Primitive, ...]

    @property
    def name(self) -> str:
        return " -> ".join(step.name for step in self.steps)

    def __call__(self, grid: Grid) -> Grid:
        out = grid.copy()
        for step in self.steps:
            out = step(out)
        return out
