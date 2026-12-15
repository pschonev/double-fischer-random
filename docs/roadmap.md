# Roadmap

Working document. Status: planning (2026-12-14). Details per section live in their own docs once work starts.

## Site structure

One static React site (Vite + TypeScript + Tailwind, GitHub Pages), with the same stack as `magsim/web`: `@tanstack/react-table`, `echarts`, `lucide-react`. Data is precomputed by Python pipelines and shipped as static files, with no backend.

| # | Section | Status | Depends on |
|---|---|---|---|
| 1 | Tournament cycle score (Candidates qualification) | spec exists (handoff doc) | own data pipeline (TWIC, FIDE list) |
| 2 | Double Fischer Random (960²) | explorer page in `web/` (see [explorer-plan.md](explorer-plan.md)) | Stockfish runs, settled sharpness definition |
| 3 | HumanEval | idea only | sections 2.1/2.2, Maia |
| 4 | Blog / news (optional) | idea only | none |

## 1. Tournament cycle score

An alternative FIDE Candidates qualification leaderboard: Best-N adjusted tournament performance rating (ATPR) over a rolling 24-month window, computed in the browser so parameters can be changed live. Full spec (data contract, maths, UI, milestones): [candidates-atpr-handoff.md](candidates-atpr-handoff.md).

- A weekly GitHub Actions pipeline ingests TWIC PGN headers and the monthly FIDE rating list and emits `performances.json`.
- The client computes the shrinkage (virtual draws at an anchor rating), eligibility floors, constrained Best-k slot selection (Year-1 cap, minimum open events, baseline fill) and presets.
- UI: a leaderboard, a player drawer with counted and dropped events (with reasons), a control panel and presets.
- Milestones: ingestion and parsing; scoring engine with Python/TypeScript parity tests; frontend; CI/CD.

Status (2026-12-15): the scoring engine (`src/candidates/scoring.py`, mirrored in `web/src/candidates/scoring.ts` and pinned by a shared parity fixture) and the leaderboard UI at `candidates/` (fixture data only, with a visible notice) exist. The ingest/parse/build pipeline is written and unit-tested on local inputs, but has not been run against TWIC or FIDE. How to run and what is open: [candidates.md](candidates.md).

Decisions since the handoff (2026-12-15, details and reasons in [candidates.md](candidates.md)): the goal is a continuous weekly rating, so recency is a time weight (full weight for 12 months, then a linear 6-month tail to zero) instead of the Year 1 / Year 2 split. A weekly rating needs a tail so less active players are still captured; a hard 12-month full-weight window matches FIDE's circuit precedent and the tournament calendar, and decay inside the window was rejected because it would push players to play right before the Candidates. Best 5 (not 6) because active top players play roughly 6 to 10 classical events a year and FIDE's circuit uses best 5 to 7, to be checked against real data (k fillable by about 80 % of the top 30 to 50 players). The older-event cap stays only as an optional parameter so the original spec is reproducible; team events count by default (league seasons pooled, see the candidates.md decision log); the leaderboard also shows FIDE Elo, a naive pooled 12-month TPR and an optional FIDE Circuit column for comparison.

Open points:

- Same repository or separate? The domain and data pipeline share nothing with DFRC, only the site shell. Suggestion: a separate pipeline package in a uv workspace (or a separate repo), with one shared site.
- The handoff spec names `httpx` and `pydantic`. Per the project guidelines use `niquests` and `msgspec` instead.
- TWIC fetching must be respectful: cached issues, low concurrency, a generic User-Agent.

## 2. Double Fischer Random (960²)

### 2.1 Exploration

A results table over all analysed positions, with filters (balance, sharpness, playability, ids, piece-placement features). Selecting a position opens an embedded Lichess analysis board for it. This is a port of the Marimo dashboard (`pschonev/dfrc_dashboard`) to React, following the `magsim/web` architecture. The old local sharpness tree viewer (`frontend/`) was removed; variant comparison stays in `poe scorecard` and `poe kd-study`. Plan: [explorer-plan.md](explorer-plan.md); code in `web/` and `src/dfrc_analysis/web/export.py`.

### 2.2 Data analysis

- Distributions of balance, sharpness and playability over all analysed positions, with the standard position (518, 518) marked as the reference.
- Volatility statement for DFRC as a whole, with confidence bounds (see `sharpness.md`, section 7.1).
- Pattern analysis: best moves and scores by setup and theme (for example bishop placement, king/rook placement, mirrored or near-mirrored setups), using `positions/similarity.py` as a starting point.
- Sibling groups (see [positions.md](positions.md); 8 positions sharing the same two setups: swap colours, reverse White's setup, reverse Black's setup; 4 for mirrored/flipped). Analyses:
  - effect of castling (`-W-`, `--B` vs `---`), of the first move (`S--` vs `---`), and of their interaction;
  - whether emerging structures under best play (pawn structures and piece placement along the analysed best lines) are more similar within a sibling group than between groups (see play similarity below).
- **Sibling conjecture:** every position with playability below the cutoff has a sibling at or above it. Finite, so it can be settled by checking all 115,440 sibling groups once everything is analysed; a single all-bad group disproves it earlier. The result depends on the fixed playability definition and cutoffs, so check robustness at nearby cutoffs and use a margin for engine noise. Early evidence comes from `--siblings` runs that analyse complete sibling groups.
- **Play similarity (later):** compare whole trees, not only setups, once enough positions are analysed (play similarity is distinct from the setup-based distances in [positions.md](positions.md)). Includes the question whether play similarity within sibling groups is higher than between groups. Stages 1 and 2 come first because they are interpretable.
  1. From our trees: compare eval and sharpness profiles per ply and best-move overlap, mapping moves between siblings (reverse = mirror files a<->h, flip = rotate the board 180 degrees and swap colours).
  2. Structures reached at the ends of the main lines: pawn structure, castled sides, material and open files as features.
  3. Research: engine embeddings (for example Lc0/Maia network activations) and embedding distances.

- **Castling effect (first evidence 2026-12-15).** Every analysis before 2026-12-15 ran without castling rights (archived in `archive/no-castling/`). A quick deterministic check (Stockfish 19, depth 20, 10 random asymmetric positions and their `-WB` siblings) found:
  - castling moved evals towards 0.00 in 13 of 20 positions (mean distance from 0.00: 89 cp without, 63 cp with), but further away in 6;
  - a position and its `-WB` sibling differ by a median 6.5 cp without castling (pure mirror noise, max 20) and 23.5 cp with castling (max 76); larger with castling in 9 of 10.
  Planned analyses:
  1. **Matched comparison:** `s2-screen-1` re-analyses the same 700 ids as the archived no-castling run `s2-night1` (420 done there) plus 518, same config, engine and mode. Root eval shift, balanced share and flips across ±50 cp, sharpness change, when castling moves first appear in the trees.
  2. **By symmetry type:** how castling affects mirrored, flipped and asymmetric positions differently, and what it does within sibling groups (mirror noise without castling is the baseline a sibling difference has to beat).
  3. **No-castling rescue:** re-analyse unbalanced positions without castling rights to find those that are balanced only without castling. They could form a fourth position category for tournaments: **no-castling positions**, played with castling disabled (see 2.3).

### 2.3 Tournament pool picker

- Generate random pools of size n from the playable set.
- Exclude starting positions from earlier pools (stored pool history).
- Optional constraints: minimum playability, diversity between positions in a pool (distance measure and diverse selection: [positions.md](positions.md)).
- Category mix, for example 25 % mirrored, 25 % flipped, 50 % asymmetric. A possible fourth category: **no-castling positions**, unbalanced with castling but balanced when castling is disabled (from the no-castling rescue analysis in 2.2). Needs an analysis mode with castling rights off, recorded in the result files so the two kinds never mix.
- Export: id list, FENs, and Lichess links.

## 3. HumanEval

A position explorer comparing evaluations: Stockfish, Maia models (human move prediction at a given rating), our sharpness scores, and others. Exploratory; no fixed scope, because measuring human difficulty is a research problem outside this project. Possible first step: show Maia move probabilities next to the sharpness tree, as a sanity check for our reach model.

## 4. Blog / news

Optional. Static Markdown posts rendered by the site, for example to publish the DFRC volatility results.

## Before the next Stockfish runs

Work that does not need Stockfish but must be done before analysing again:

0. **Id convention and run tool (done 2026-12-14).** `dfrc_id = chess960_to_dfrc_uid(white_id, black_id)` is the single source of truth and the file name. The 73 old XS files were named with the swapped pair; `scripts/migrate_legacy_ids.py` moved them to `analysis/legacy-xs/` (benchmark repeats: `scripts/import_benchmark.py`). On 2026-12-15 all results so far were found to lack castling rights and were archived in `archive/no-castling/`; analysis restarts from zero.
   - Layout: results in `analysis/<run>/<dfrc_id>.json`, one manifest `runs/<run>.toml` per run (config, seed, ordered ids, chunk size). The web viewer keys nested runs as `<run>:<dfrc_id>`.
   - Commands: `poe run-create <name> --config S2 --sample N --seed S [--include-standard]` (draws only ids not analysed and not in another manifest), `poe run-start <name> --threads 12 --hash 2048` (resumable, never overwrites a result), `poe run-status <name>`, `poe run-pack <name> [--delete-json]` (immutable Parquet parts in `results/`, see "Result storage at full scale").
   - **Symmetry types, sibling groups, diverse sampling (done 2026-12-14).** `positions/siblings.py` (symmetry types, sibling groups, operation codes), `positions/diversity.py` (distance matrix, coverage-first farthest-point selection), `runs/sampling.py`. `run-create` gains `--strategy diverse|random`, `--mix`, `--siblings`, `--candidates`; manifests record `strategy`, `mix`, `siblings`; `run-status` shows done/total per symmetry type. See [positions.md](positions.md). Diverse sampling biases outlier rates: use `--strategy random` for population statements.
   - This is the single-worker version of the remote worker design below; claims via branches come later.
1. **Analyzer correctness**
   - The transposition table returns a cached node with the first path's `move`.
   - `scripts/run_analysis.py` imports a removed function.
   - `tests/test_analysis_results.py` fails to import.
   - Check that new-format output stores true moves and `legal_moves` for every node.
2. **Pruning policy.** The analyzer prunes on absolute `|eval| >= prune_threshold` (and skips the root expansion at `root_threshold`), while `relative_lines` judges moves relative to the best sibling. Decide the threshold per config (the REF config uses 150), and whether pruning should stay absolute.
3. **Sampling.** Random balanced positions need a root-only evaluation pass first, then expansion of the balanced ones. Record which positions were sampled and how, so the outlier rate is unbiased.
4. **Configs.** `S` (k=5, d=4) for the 300-position screen and `REF` (k=8, d=6) for the reference sample; check cost per engine call.
5. **DB pipeline.** `analysis/eval.py` still uses `count_v1`; switch to `line_traps` (the explorer default since 2026-12-15).
6. **Guideline refactor** of the legacy modules (see below).
7. **Remote workers** (see below), so large runs don't have to run locally.

## Remote analysis workers

Goal: start a Docker container on any machine (VPS, spare PC, cloud spot instance) and have it analyse positions, without two workers analysing the same positions and without manual result handling.

### Design

- **Image.** A pinned Stockfish version plus the package, built by a GitHub Action and pushed to GHCR. Every worker uses the same engine build, so evals are comparable across machines (see R19 in `sharpness.md`). The only configuration is environment variables: `GITHUB_TOKEN` (fine-grained, this repo only, contents and pull-request write), `RUN_ID`, and optionally `THREADS` and `HASH_MB`.
- **Run manifest.** Each analysis campaign is a file committed to the repo, for example `runs/<run_id>.toml`. It holds the config id, the seeded list of DFRC ids (for example the 300-position screen) and the chunk size (for example 10 positions). Because the manifest is in git, the sample is fixed and reproducible.
- **No overlap: claim by branch.** A worker claims a chunk by creating the branch `claim/<run_id>/<chunk>` through the GitHub API. Creating a ref that already exists fails, so exactly one worker wins each chunk, and GitHub is the only lock needed (no queue, no server). A worker tries chunks in order and skips any that already have a claim branch or merged results.
- **Results back to GitHub.** The worker commits one JSON file per position (`analysis/<run_id>/<dfrc_id>.json`, with config, engine and timestamp in `meta`) to its claim branch and opens a PR. A validation Action checks the schema, that the config and engine match the manifest, that the replayed moves are legal, and that there are no duplicates. It then auto-merges and deletes the branch.
- **Crashed workers.** A scheduled Action deletes claim branches with no new commit for N hours (for example 2 × the expected chunk time), so the chunk becomes claimable again. Writing results is idempotent: same run, same id, same path.
- **Progress.** A small CLI command (and later a page on the site) reads the manifest and the merged files and reports done, claimed and open chunks.

### Notes

- This replaces the older PR-based contributor flow (`Taskfile.sh`, `scripts/fetch_position.py`, `scripts/handle_prs.py`, `.github/workflows/*`), which is partly broken (for example the `srcripts/` path typo and missing dependencies). The idea is the same, but it uses one Python worker instead of bash and `gh` calls.
- Storage: see "Result storage at full scale" below. Workers would write their chunk as an immutable Parquet part instead of JSON files.
- GitHub Actions runners could act as workers too (a matrix of jobs, free for public repos), but large compute jobs unrelated to building or testing the software may violate GitHub's Actions terms. Prefer your own machines or a VPS.
- Hosting is undecided. CPU-dense cloud VMs or spot instances are cheapest per engine hour. The worker needs no inbound network access.

Order: after the analyzer fixes and the batch-vs-single benchmark, because the benchmark decides the worker's engine mode.

## Result storage at full scale

Goal: a plan for storing and serving all 921,600 analysed positions, for example after a cloud campaign, without losing any data and without the UI ever downloading the full trees.

### Sizes (measured on 312 positions, 2026-12-15, zstd level 19)

| Data | Per position | 921,600 positions |
|---|---|---|
| Tree (moves, both evals, structure, terminal flags) | 1.15 KB (about 2.4 bytes per node) | about 1.1 GB |
| Principal variations, full | 2.4 KB | about 2.2 GB |
| Per-position summary (setups, type, group, root eval, scores) | well under 0.1 KB | tens of MB |

The PVs are kept in full. They are the only data beyond the tree depth and are needed for pool stability checks, move and structure analysis, and for testing whether small trees predict what bigger trees show.

### Working format (implemented 2026-12-15)

- The analyzer writes JSON per position while a run is going (resumable, crash safe). `analysis/**/*.json` is git-ignored.
- After a run (or a run part) it is packed into immutable Parquet parts in `results/` (committed): `<run>.part-NN.nodes.parquet`, `<run>.part-NN.pv.parquet` and `<run>.part-NN.positions.parquet` (params, analyzer, meta). A part is never rewritten; new results go into a new part, so git stores each result exactly once.
- Packing is lossless and checked by a round trip (byte-identical msgspec JSON encoding) before the part is kept and before any JSON is deleted.
- Command: `poe run-pack <run> [--delete-json]` (or `--all`, with `--analysis-dir` and `--results-dir` for the archive). Run start, status, the explorer export and the k/d study read packed and unpacked results; packed ids are never re-analysed.

### Full-scale layout (later)

Once the space is (close to) complete, the run parts are consolidated into a few large files, sorted by DFRC id so that compression is best and ranges are contiguous:

| File | Contents | Consumer |
|---|---|---|
| `positions.parquet` | one row per position: setups, symmetry type, sibling group, root eval, balance, sharpness, playability, run, config, engine | the explorer table and filters; small enough to download whole |
| `nodes.parquet` | all tree nodes without PV, row groups by DFRC id range | sharpness recomputation, k/d studies, an on-demand tree view |
| `pv.parquet` | all PVs keyed by (position, node), row groups by DFRC id range | pattern and structure analysis, pool stability checks |
| precomputed analysis tables | aggregates for the analysis page (distributions, per type, per sibling group) | the analysis page (not designed yet) |

- **Streaming instead of downloading.** Parquet's row groups and page index allow a browser or script to fetch only the byte ranges for one position or one id range via HTTP range requests (for example with DuckDB-WASM or hyparquet). The UI loads `positions.parquet` (or the existing JSON export) at startup and fetches a single tree only when a position is opened. The PV file is never loaded by the UI by default.
- **Hosting options**, to be decided when it becomes relevant:
  - **Hugging Face dataset:** made for large Parquet datasets, versioned, supports range requests and has a dataset viewer. Probably the best fit for public research data.
  - **GitHub Release assets:** simple, up to 2 GB per file, stays next to the code. Range requests work through redirects, but CORS for browser access needs checking.
  - **Git LFS:** keeps everything in the repo, but GitHub's free LFS bandwidth and storage quotas are small, and GitHub Pages does not serve LFS files.
- **Git keeps** the run manifests, the packing code and a checksum list of the published files, so every published dataset is traceable to the runs that produced it.
- **Versioning.** A published dataset gets a version (engine, configs, date). A re-analysis with a newer Stockfish is a new dataset version, never an in-place change.

## Python guideline status (2026-12-14)

`sharpness/` and `web/` follow the guidelines (frozen dataclasses, `Literal`, pure functions, logging). Legacy code does not yet:

- `Enum`: `analysis/config.py` (`ConfigId`), `scripts/utils.py` (`PRAnalysisLabel`).
- `print`: `positions/sampling.py`, `scripts/fetch_position.py`.
- Classes that are not dataclasses: `AsyncTranspositionTable`, `AsyncEngineManager` (`analysis/analyzer.py`), `RecentIndices` (`positions/sampling.py`).
- Broad `except Exception`: `analysis/analyzer.py`, `scripts/handle_prs.py`, `scripts/utils.py`.
- CLI libraries: `argparse` in `scripts/run_analysis.py` and `cyclopts` elsewhere; the guidelines prefer `cappa`.
- Done 2026-12-14: one analyzer core behind an `Evaluator` interface with `batch`/`single` modes; transposition table keyed by (position, ply); parent multipv eval stored per node; `root_threshold`/`prune_threshold`; checkmate/stalemate kept; `meta` (engine, config, mode, timestamp) in output.
- `tests/test_tree_conversion.py`: two tests fail on the committed code too (expects `2n + 1` instead of `2n` for the nested-set right value; sample file with an unbalanced root expected to have children).
- Tooling: `pyproject.toml` configures pyright; the guidelines use pyrefly, which is not set up. `pandas` is a dependency but unused.
