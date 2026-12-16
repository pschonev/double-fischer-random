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
- **At most one member per sibling group in a pool** (no position is a mirrored or colour-swapped version of another). Diversity is measured between groups: the smallest setup distance between two groups, counting a setup and its reversed version as equal. Measured 2026-12-16: the plain setup distance does not see siblings as similar (median 0.70 within a group vs 0.73 for random pairs), so this rule is needed. After choosing groups, each group is represented by the member that best fits the eval pairing (members of a large group spread over 63–277 cp, so a group usually has a member at the level a pair needs).
- Repeats across tournaments: no sibling group twice within a season; if mirrored/flipped groups (480) run short, lower their share of games.
- Export: id list, FENs, and Lichess links.

### 2.4 Tournament formats (ideas, 2026-12-16)

- **Best of two (BO2).** Colours swap between the games, as players expect. The two positions form a pair with the same sign and a similar eval (difference ≤ ~10 cp, about engine noise), e.g. +0.20/+0.25, 0.00/+0.05 or −0.15/−0.10, so each player gets each advantage once. The eval is hidden from players and published after the match. Same position twice is rejected as default (game 2 is no longer fresh); the mirror sibling (`-WB`) is a conservative option. The swap sibling (`S--`) does not work: the better setup travels with the player.
- **Supply for pairs.** Mirrored and flipped positions are almost all "White slightly better" (+0.10…+0.40); low and Black-favoured levels come from asymmetric positions. Later: pair by expected self-play score instead of raw eval once the self-play studies show how eval maps to score.
- **Swiss (online, speed).** See "Swiss with varying positions" below.
- **Armageddon tiebreak as a handicap auction.** Players bid how large a disadvantage (in 5 cp steps) they accept to get draw odds; the position is served from a low-sharpness bucket within ±5 cp of the winning bid, swap siblings give the other colour.

#### Swiss with varying positions

- One position per round for all boards (everyone plays the same position in a round).
- A player's **position advantage** after r rounds: A = Σ e_i over rounds with White − Σ e_i over rounds with Black (e_i = eval of round i's position, White's view). In standard chess e_i is the same every round, so A is just e × colour difference, which Swiss colour rules already balance; varying positions add a third dimension.
- Options, simplest first:
  1. **Narrow band:** all positions of a tournament in one eval band of the same sign (e.g. +0.10…+0.35, like standard chess). Then A ≈ e × colour difference and the usual colour rules suffice. No new rules.
  2. **Paired rounds:** rounds 2k−1 and 2k use positions with the same sign and similar eval (the BO2 pair rule). With alternating colours, A cancels per pair of rounds; deviations come only from colour floats.
  3. **Advantage-aware colour allocation:** the pairing program keeps score groups as usual but, where colour rules leave a choice, gives White to the player with the lower A (generalises "colour difference" to "advantage difference").
  4. Publish A per player after the event (transparency, "position luck").
- **Check the size first:** in speed chess, human errors dominate; a 0.2–0.3 eval difference may move the expected score only by a few percent. The weak-strength series of the self-play studies estimates eval → score; if the effect over 10 rounds is far below opponent-strength luck, option 1 or 2 is enough.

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

Goal: start a Docker container on any machine (VPS, spare PC, cloud spot instance, the Mac) and have it analyse positions, without two workers analysing the same positions and without manual result handling. Design updated 2026-12-16 for Parquet results.

### Deployment

```sh
docker run -e GITHUB_TOKEN=... -e RUN=s2-small-all ghcr.io/<owner>/dfrc-worker
```

- **Image.** A pinned Stockfish build plus the package and the repo's config files, built by a GitHub Action and pushed to GHCR. Every worker uses the same engine build, so evals are comparable across machines (R19 in `sharpness.md`). The image contains no secrets.
- **Settings.** `GITHUB_TOKEN` and `RUN` are required; `THREADS` (default: all cores), `HASH_MB` (default: a share of RAM), `CHUNK_SIZE` and `REPO` are optional.
- **Lifecycle.** The worker loops claim → analyse → publish until no open chunk is left, then exits. Restarting it is always safe.

### Work split: claims as git refs

- **Chunks.** The run manifest (`runs/<run>.toml`, in git) fixes the ordered id list and the chunk size; chunk n is the n-th slice. The sample is reproducible because the manifest is versioned.
- **Claim.** A worker claims chunk n by creating the ref `refs/claims/<run>/<n>` through the GitHub API, pointing at a tiny commit whose message holds worker id and start time. Creating a ref that already exists fails, so exactly one worker wins each chunk and GitHub is the only lock (no queue, no server).
- **Open chunk** = no claim ref, no results in `main` and no open result PR (the worker drops its claim once the PR is open, so the PR keeps the chunk busy until it is merged or closed).
- **Crashed workers.** The worker moves its claim to a new heartbeat commit every few minutes. A scheduled Action deletes claims whose heartbeat is older than 2 × the expected chunk time, so the chunk becomes claimable again.

### Results back to GitHub

- The worker packs its finished chunk into immutable Parquet files `results/<run>.chunk-NNNN.{nodes,pv,positions}.parquet` (same format and round-trip check as `run-pack`), pushes them on the branch `results/<run>/<n>` and opens a PR.
- A validation Action checks the schema, that engine and config match the manifest, that the ids are exactly that chunk's ids and not yet in `main`, and that all moves are legal. It then squash-merges the PR and deletes the branch and the claim ref.
- Why a PR rather than a direct push to `main`: a worker only needs to push branches; what enters `main` is decided by the validation Action, so a buggy worker cannot corrupt the data.
- **Token.** A fine-grained token for this repo only, with Contents and Pull requests read/write. Other people running workers would need either such a token or a fork-based flow (same validation).

### Limits and housekeeping

| Topic | Limit | Answer |
|---|---|---|
| Files in git | 3 files per chunk | merge finished runs into one part per run (below) |
| PRs and Actions | one PR and ~3 Action minutes per chunk | free for public repos; use bigger chunks on big machines |
| API rate limit | 5,000 requests/hour per token | a chunk needs about 10 requests |

- **Merge per run.** When a run is complete, a manual Action merges its chunk files into one part per run in a single PR and deletes the chunk files.
- **Final dataset.** The large sorted files go outside git (see "Result storage at full scale"); git keeps manifests and checksums.

### Rejected alternatives

- One branch per worker, results only at the end: a crash loses the whole branch's work.
- A small server or queue (e.g. a Cloudflare Worker with KV): more robust under heavy concurrency, but an extra service to run; not needed for a handful of workers.
- GitHub Actions runners as workers: compute jobs unrelated to the software likely violate GitHub's Actions terms.

### Build steps

1. `runs work <run>`: claim, analyse, pack, push, PR, release (reusing `analyse_run` and packing). Implemented 2026-12-16 (`runs/work.py`, `runs/store.py`, `runs/github.py`).
2. Dockerfile with pinned Stockfish, plus a GHCR build workflow. Implemented 2026-12-16; the Stockfish checksum must be filled in.
3. Validation and auto-merge workflow for result PRs. Implemented 2026-12-16 (`runs/validate.py`, `validate-results.yml`).
4. Stale-claim cleanup workflow. Implemented 2026-12-16 (`cleanup-claims.yml`).
5. `run-status` shows claimed chunks. Implemented 2026-12-16.
6. Later: merge workflow for finished runs.

This replaces the older PR-based contributor flow (`Taskfile.sh`, `scripts/fetch_position.py`, `scripts/handle_prs.py`, `.github/workflows/{validate_pr,merge_pr,cleanup_stale_prs}.yml`), which is broken.

### Open contribution (later)

For strangers who should not get write access. The worker, the Parquet chunk format and the validation stay the same; only the claim/publish implementation (`WorkStore`) changes.

- **Fork + draft-PR claims.** The worker forks the repo once, creates `results/<run>/<chunk>` in its fork and immediately opens a draft PR against the main repo. Open PRs are public, so other workers skip those chunks. It pushes the Parquet files and marks the PR ready. A cleanup Action closes stale drafts.
- **Clashes.** Two workers can only collide if they pick the same chunk within the few seconds between listing open chunks and opening the draft PR. Picking a random open chunk makes this negligible while many chunks are open (10 workers, 1,000 open chunks, ~25 min per chunk: roughly one wasted chunk per 30,000 claims). It only becomes noticeable at the tail of a run with a handful of open chunks; a duplicate costs one chunk of compute and is rejected by the validation.
- **Login without tokens.** GitHub device flow ("open github.com/login/device and enter ABCD-1234") via a small OAuth app registered by the maintainer (public client id, no server).
- **Trust.** For every PR, an Action recomputes 1–2 random nodes at the original depth and compares them within normal engine noise. Fabricated numbers fail with high probability. Later options: double analysis of a sample of chunks, or auto-merge only after a few accepted chunks.
- **Security for the repo.** The validation checks out the maintainer's code and reads the uploaded Parquet files as data only; merging runs in a separate `workflow_run` workflow, never `pull_request_target` with fork code. Branch protection on `main`.
- **Security for the contributor.** Public source, image built by a GitHub Action with provenance attestation, no inbound ports, only outbound HTTPS to `api.github.com`, non-root, CPU limit via `--cpus`.
- **Comparable results.** Everyone uses the same pinned Stockfish version, downloaded by the worker from the official release; fixed-depth single-thread searches give the same result on every CPU build. The engine build is recorded in the result metadata.
- **Organisation.** Fine-grained tokens for trusted collaborators only cover repos owned by the token owner or an organisation they belong to; moving the repo to a free GitHub organisation allows repo-scoped tokens for members.

#### Making it easy to join

| Path | Steps for the contributor | Who |
|---|---|---|
| `uvx dfrc-worker` (package published to PyPI) | install uv (one line), run one command; the worker downloads the pinned Stockfish binary for the platform (Linux, macOS, Windows), does the device-flow login and starts | chess fans on their own PC or laptop |
| Docker | `docker run ghcr.io/<owner>/dfrc-worker` | cloud VMs, servers |
| Repo clone + `uv run poe run-work` | clone, `uv sync`, Stockfish on PATH | developers |

The `uvx` path needs no git, no Docker and no manual Stockfish install. A friendly status line (positions done, ETA, thanks) and a public contributor list on the site help motivation. A one-click desktop app is possible later but not needed first.

#### Contributors and incentives (later)

- **Order.** Trusted workers first (the maintainer's own machines and cloud VMs), then open contribution, then incentives.
- **Contributor list and leaderboard** on the site: positions analysed, engine hours, first contribution, per GitHub account; read from the merged result PRs, so no extra bookkeeping.
- **Personal touch:** "your positions" in the explorer (filter by contributor), a short thank-you in the worker's status line, milestones (1,000 / 10,000 / 100,000 positions).
- **Campaign progress page:** share of the space analysed, per symmetry type and per run, with an ETA at the current pace.

### Compute sources

Notes from memory (2026-12-16, not re-verified against current provider terms):

| Source | What is free | Usefulness for Stockfish |
|---|---|---|
| Oracle Cloud Always Free | Ampere A1 Arm, 4 cores + 24 GB RAM, permanently | the only free tier with sustained, non-burstable CPU; roughly 100–200 positions per day; capacity is often scarce and idle instances get reclaimed (not an issue at 100 % CPU) |
| Google Cloud free trial | $300 credit for 90 days; trial accounts limited to about 8 vCPUs at once | about 8 spot vCPUs for 90 days, very roughly 20,000–30,000 positions |
| AWS free plan | new accounts get up to $200 credit for 6 months | similar order as Google if compute-optimized spot instances are allowed on the free plan |
| Azure free account | $200 credit for 30 days, low vCPU quota | a few thousand positions |
| Always-free micro VMs (e2-micro, t3/t4g.micro, B1s) | burstable, about 10–25 % of one core sustained | not worth it |

- Spot/preemptible VMs suit the worker: a preempted VM loses at most one chunk, which the stale-claim cleanup releases.
- Set budget alerts and caps before starting; trial accounts usually do not charge unless upgraded, but terms change.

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

### Explorer data file (decided 2026-12-16)

The explorer loads one small table of measured values; everything derivable from the DFRC id is computed in the browser.

- **Stored per position (5 values):** `id` (DFRC id), `cp` (root eval, integer cp), `mate` (root mate or null), `sw` and `sb` (White and Black sharpness as integers 0–100, i.e. two decimals, one byte each), plus `run` as an index into a small run table (run name, config, engine, date).
- **Computed in the browser, not stored:** White and Black Chess960 ids and setups, symmetry type, sibling group and operation code, FEN, balance, total sharpness and playability (from the score definition in `meta.json`). Measured: decoding all 921,600 ids takes about 17 ms in JavaScript, so no Rust/C/WASM is needed; setups and FEN are only computed for visible rows.
- **First page first.** A tiny `first-page.json` (the 25 rows of the default sort) renders immediately; the full table loads right after in the background. Sorting, filtering and paging run locally once it is there.
- **Sizes (gzipped):** today 43 KB → about 5 KB; 50,000 positions about 310 KB; all 921,600 about 5.7 MB.
- **Measured alternatives:** a single DFRC id column is slightly smaller than separate White/Black ids for a sparse table (163 vs 168 KB per 46,000 rows; 37 KB with delta encoding). For the complete space no id column is needed at all (row index = DFRC id). Sharpness as one byte instead of float64: 123 KB → 52 KB per 46,000 pairs.
- **From about 50,000 positions:** switch the same columns to a binary format (Parquet with a small reader such as hyparquet, or typed arrays): about 2–3 MB for the full space.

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
