# grid-grammar

`grid-grammar` is a tiny ARC-style lab for building and inspecting reasoning systems one layer at a time.

The current version is intentionally small:
- grids are plain NumPy arrays
- objects are connected components over color
- constraints are explicit input/output invariants
- programs are short compositions of hand-written primitives
- search is simple brute-force enumeration

That makes it easy to inspect what is happening today, while leaving clear seams for:
- constraint-guided reasoning
- program search over a richer DSL
- object and graph-based representations
- later, learned proposals or world models

## Repo shape

- `src/gg/grids.py`: basic grid helpers
- `src/gg/objects.py`: object extraction via 4-connected components
- `src/gg/primitives.py`: small transformation library
- `src/gg/dsl.py`: compositional programs
- `src/gg/search.py`: enumerate-and-test search
- `src/gg/constraints.py`: inspectable invariants over training pairs
- `src/gg/viz.py`: quick matplotlib visualizations
- `scripts/solve_task.py`: thin script wrapper
- `notebooks/00_explore_one_task.ipynb`: notebook playground

## Setup

### Poetry

This repo uses Poetry for packaging and dependencies, with the virtualenv created inside the project as `.venv/`.

```bash
poetry install
```

### Conda + Poetry

If you prefer Conda for Python/version management:

```bash
conda env create -f environment.yml
conda activate grid-grammar
poetry install
```

The Conda env is just the bootstrap interpreter plus Poetry. Project dependencies still come from `pyproject.toml`, so there is one main source of truth.

## Cursor

Cursor should pick up `.vscode/settings.json` and use:

```bash
.venv/bin/python
```

If needed, run:

```bash
poetry install
```

and then manually select the interpreter at `.venv/bin/python`.

## Usage

Run the solver against an ARC-style task JSON:

```bash
poetry run gg-solve path/to/task.json
```

or:

```bash
poetry run python -m gg.cli path/to/task.json
```

What it currently does:
- loads the task
- prints constraint profiles for each training pair
- searches over short primitive programs
- applies the first exact-match program to the test input

For visual inspection, use the notebook or import `show_grid` / `show_task` from `gg.viz`.

## Design goal

This is not trying to be a full ARC system yet. The goal is to keep the core loop small enough to understand in one sitting, while organizing the code so we can grow it without throwing it away.
