from __future__ import annotations

import sys

import numpy as np

from gg.constraints import profile_constraints
from gg.io import load_task, task_id_from_path
from gg.search import find_program


def main(task_path: str | None = None) -> None:
    if task_path is None:
        if len(sys.argv) != 2:
            raise SystemExit("Usage: python -m gg.cli <path_to_task.json>")
        task_path = sys.argv[1]

    task = load_task(task_path)
    task_id = task_id_from_path(task_path)

    train_pairs = [
        (np.array(pair["input"], dtype=int), np.array(pair["output"], dtype=int))
        for pair in task["train"]
    ]

    print(f"Task: {task_id}")
    print()
    print("Constraint profiles on training pairs:")
    for i, (inp, out) in enumerate(train_pairs):
        print(f"  train[{i}]: {profile_constraints(inp, out)}")

    print()
    program = find_program(train_pairs, max_depth=2)

    if program is None:
        print("No exact program found up to depth 2.")
        return

    print(f"Found program: {program.name}")

    test_input = np.array(task["test"][0]["input"], dtype=int)
    pred = program(test_input)

    print()
    print("Prediction for test input:")
    print(pred)


if __name__ == "__main__":
    main()
