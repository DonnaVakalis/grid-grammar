from __future__ import annotations

from itertools import product

import numpy as np

from gg.dsl import Program
from gg.primitives import PRIMITIVES

Grid = np.ndarray


def program_matches_examples(program: Program, train_pairs: list[tuple[Grid, Grid]]) -> bool:
    for inp, target in train_pairs:
        pred = program(inp)
        if pred.shape != target.shape:
            return False
        if not np.array_equal(pred, target):
            return False
    return True


def enumerate_programs(max_depth: int = 2):
    for depth in range(1, max_depth + 1):
        for steps in product(PRIMITIVES, repeat=depth):
            yield Program(steps=tuple(steps))


def find_program(train_pairs: list[tuple[Grid, Grid]], max_depth: int = 2) -> Program | None:
    for program in enumerate_programs(max_depth=max_depth):
        if program_matches_examples(program, train_pairs):
            return program
    return None
