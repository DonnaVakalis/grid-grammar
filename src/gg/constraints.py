from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

from gg.objects import extract_objects

Grid = np.ndarray


@dataclass(frozen=True)
class Constraint:
    name: str
    fn: Callable[[Grid, Grid], bool]

    def __call__(self, inp: Grid, out: Grid) -> bool:
        return self.fn(inp, out)


def same_color_set(inp: Grid, out: Grid) -> bool:
    return set(np.unique(inp)) == set(np.unique(out))


def output_not_larger(inp: Grid, out: Grid) -> bool:
    return out.shape[0] <= inp.shape[0] and out.shape[1] <= inp.shape[1]


def same_nonzero_count(inp: Grid, out: Grid) -> bool:
    return int((inp != 0).sum()) == int((out != 0).sum())


def same_object_count(inp: Grid, out: Grid) -> bool:
    return len(extract_objects(inp, background=0)) == len(extract_objects(out, background=0))


def same_object_shapes_ignoring_translation(inp: Grid, out: Grid) -> bool:
    in_shapes = sorted(obj.shape_relative for obj in extract_objects(inp, background=0))
    out_shapes = sorted(obj.shape_relative for obj in extract_objects(out, background=0))
    return in_shapes == out_shapes


CONSTRAINTS: list[Constraint] = [
    Constraint("same_color_set", same_color_set),
    Constraint("output_not_larger", output_not_larger),
    Constraint("same_nonzero_count", same_nonzero_count),
    Constraint("same_object_count", same_object_count),
    Constraint(
        "same_object_shapes_ignoring_translation",
        same_object_shapes_ignoring_translation,
    ),
]


def profile_constraints(inp: Grid, out: Grid) -> dict[str, bool]:
    return {constraint.name: constraint(inp, out) for constraint in CONSTRAINTS}
