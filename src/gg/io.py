from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def load_task(path: str | Path) -> dict[str, Any]:
    path = Path(path)
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def task_id_from_path(path: str | Path) -> str:
    return Path(path).stem