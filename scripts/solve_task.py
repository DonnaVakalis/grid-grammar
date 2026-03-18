from __future__ import annotations

import sys

from gg.cli import main


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("Usage: python scripts/solve_task.py <path_to_task.json>")

    main(sys.argv[1])
