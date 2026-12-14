# Roadmap

Working document. Status: planning (2026-12-14). Details per section live in their own docs once work starts.

## Site structure

One static React site (Vite + TypeScript + Tailwind, GitHub Pages), with the same stack as `magsim/web`: `@tanstack/react-table`, `echarts`, `lucide-react`. Data is precomputed by Python pipelines and shipped as static files, with no backend.

| # | Section | Status | Depends on |
|---|---|---|---|
| 1 | Tournament cycle score (Candidates qualification) | spec exists (handoff doc) | own data pipeline (TWIC, FIDE list) |
| 2 | Double Fischer Random (960²) | sharpness viewer prototype in `frontend/` | Stockfish runs, settled sharpness definition |
| 3 | HumanEval | idea only | sections 2.1/2.2, Maia |
| 4 | Blog / news (optional) | idea only | none |

## 1. Tournament cycle score

An alternative FIDE Candidates qualification leaderboard: Best-N adjusted tournament performance rating (ATPR) over a rolling 24-month window, computed in the browser so parameters can be changed live.

- A weekly GitHub Actions pipeline ingests TWIC PGN headers and the monthly FIDE rating list and emits `performances.json`.
- The client computes the shrinkage (virtual draws at an anchor rating), eligibility floors, constrained Best-k slot selection (Year-1 cap, minimum open events, baseline fill) and presets.
- UI: a leaderboard, a player drawer with counted and dropped events (with reasons), a control panel and presets.
- Milestones: ingestion and parsing; scoring engine with Python/TypeScript parity tests; frontend; CI/CD.

Open points:

- Same repository or separate? The domain and data pipeline share nothing with DFRC, only the site shell. Suggestion: a separate pipeline package in a uv workspace (or a separate repo), with one shared site.
- The handoff spec names `httpx` and `pydantic`. Per the project guidelines use `niquests` and `msgspec` instead.
- TWIC fetching must be respectful: cached issues, low concurrency, a generic User-Agent.

## 2. Double Fischer Random (960²)

### 2.1 Exploration

A results table over all analysed positions, with filters (balance, sharpness, playability, ids, piece-placement features). Selecting a position opens an embedded Lichess analysis board for it. This is a port of the Marimo dashboard (`pschonev/dfrc_dashboard`) to React, following the `magsim/web` architecture. The current sharpness tree viewer (`frontend/`) becomes a detail view of a position.

### 2.2 Data analysis

- Distributions of balance, sharpness and playability over all analysed positions, with the standard position (518, 518) marked as the reference.
- Volatility statement for DFRC as a whole, with confidence bounds (see `sharpness.md`, section 7.1).
- Pattern analysis: best moves and scores by setup and theme (for example bishop placement, king/rook placement, mirrored or near-mirrored setups), using `positions/similarity.py` as a starting point.

### 2.3 Tournament pool picker

- Generate random pools of size n from the playable set.
- Exclude starting positions from earlier pools (stored pool history).
- Optional constraints: minimum playability, diversity between positions in a pool.
- Export: id list, FENs, and Lichess links.

## 3. HumanEval

A position explorer comparing evaluations: Stockfish, Maia models (human move prediction at a given rating), our sharpness scores, and others. Exploratory; no fixed scope, because measuring human difficulty is a research problem outside this project. Possible first step: show Maia move probabilities next to the sharpness tree, as a sanity check for our reach model.

## 4. Blog / news

Optional. Static Markdown posts rendered by the site, for example to publish the DFRC volatility results.

## Before the next Stockfish runs

Work that does not need Stockfish but must be done before analysing again:

1. **Analyzer correctness**
   - The transposition table returns a cached node with the first path's `move`.
   - `scripts/run_analysis.py` imports a removed function.
   - `tests/test_analysis_results.py` fails to import.
   - Check that new-format output stores true moves and `legal_moves` for every node.
2. **Pruning policy.** The analyzer prunes on absolute `|eval| >= balanced_threshold`, while `relative_lines` judges moves relative to the best sibling. Decide the threshold per config (the REF config uses 150), and whether pruning should stay absolute.
3. **Sampling.** Random balanced positions need a root-only evaluation pass first, then expansion of the balanced ones. Record which positions were sampled and how, so the outlier rate is unbiased.
4. **Configs.** `S` (k=5, d=4) for the 300-position screen and `REF` (k=8, d=6) for the reference sample; check cost per engine call.
5. **DB pipeline.** `analysis/eval.py` still uses `count_v1`; switch to `relative_lines` once the definition is settled.
6. **Guideline refactor** of the legacy modules (see below).

## Python guideline status (2026-12-14)

`sharpness/` and `web/` follow the guidelines (frozen dataclasses, `Literal`, pure functions, logging). Legacy code does not yet:

- `Enum`: `analysis/config.py` (`ConfigId`), `scripts/utils.py` (`PRAnalysisLabel`).
- `print`: `positions/sampling.py`, `scripts/fetch_position.py`.
- Classes that are not dataclasses: `AsyncTranspositionTable`, `AsyncEngineManager` (`analysis/analyzer.py`), `RecentIndices` (`positions/sampling.py`).
- Broad `except Exception`: `analysis/analyzer.py`, `scripts/handle_prs.py`, `scripts/utils.py`.
- CLI libraries: `argparse` in `scripts/run_analysis.py` and `cyclopts` elsewhere; the guidelines prefer `cappa`.
- Duplicate analyzers: `analysis/analyzer.py` (async) and `analysis/single_instance_analyzer.py`.
- Tooling: `pyproject.toml` configures pyright; the guidelines use pyrefly, which is not set up. `pandas` is a dependency but unused.
