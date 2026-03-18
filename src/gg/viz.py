from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np

ARC_CMAP = plt.cm.get_cmap("tab10", 10)


def show_grid(grid: np.ndarray, title: str | None = None) -> None:
    plt.figure(figsize=(3, 3))
    plt.imshow(grid, cmap=ARC_CMAP, vmin=0, vmax=9, interpolation="nearest")
    plt.xticks([])
    plt.yticks([])
    if title:
        plt.title(title)
    plt.show()


def show_task(task: dict) -> None:
    for i, pair in enumerate(task["train"]):
        show_grid(np.array(pair["input"], dtype=int), title=f"train {i} input")
        show_grid(np.array(pair["output"], dtype=int), title=f"train {i} output")

    for i, pair in enumerate(task["test"]):
        show_grid(np.array(pair["input"], dtype=int), title=f"test {i} input")