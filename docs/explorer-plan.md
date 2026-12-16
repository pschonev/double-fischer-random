# DFRC explorer: implementation plan

Status: approved 2026-12-15. Section 2.1 of [roadmap.md](roadmap.md).

## Goal

A static React page (GitHub Pages, no backend) that lists every analysed DFRC position in a filterable, sortable table. Selecting a row shows the position in an embedded Lichess analysis board, together with its scores and its sibling group. It replaces the marimo notebook in `pschonev/dfrc_dashboard`, which has a table with single selection, a Lichess embed and a short glossary.

## References

- **Function:** `pschonev/dfrc_dashboard`, `notebooks/dfrc_analysis.py`. A table over a Parquet export with 21 columns, row selection, a Lichess iframe built from `embed/analysis?fen=...`, and a glossary.
- **Stack and structure:** `/Users/pschonev/Projects/private/magsim/web`. Vite 6, React 19, TypeScript, Tailwind 4, `@tanstack/react-table` v9, `lucide-react`, `base: "./"`, and a `deploy.yml` that runs a Python asset step, then `npm ci` and `npm run build`, and uploads `web/dist`.

## Design

### 1. Data export (Python): `src/dfrc_analysis/web/export.py`, run as `poe web-export`

- **Input:** all result files under `analysis/`, loaded with the existing `load_trees`.
- **One row per DFRC id.** When a position has several results (legacy XS, benchmark repeats, new runs), the largest config wins (REF > S2 > S > XS). Ties go to the newest timestamp.
- **Slim data contract (decided 2026-12-16, see roadmap.md "Explorer data file"):**
  - `positions.json`, columnar, sorted by id: `id`, `cp`, `mate`, `sw`, `sb`, `run`. `sw` and `sb` are White's and Black's sharpness as integers 0-100 (two decimals), null when the tree has no sharpness (root only). `run` indexes `meta.runs`.
  - `meta.json`: build time, number of positions, config and symmetry counts, `runs` (`name`, `config`, `engine` (null for legacy files), `analysed_from`, `analysed_to`: timestamp range of that run's exported positions) and the score definition.
  - `first-page.json`: the same columns for the first 25 rows of the explorer's default view (no sort set, so ascending id). It is rendered first; `positions.json` follows in the background.
  - Computed in the browser, not stored: White/Black Chess960 ids, symmetry, sibling group, operation code, eval in pawns, balance, total sharpness, playability (`web/src/scores.ts`, from the score definition in `meta.json` and the rounded `sw`/`sb`), and lazily the setups and FEN (`web/src/setups.ts`).
  - Python and TypeScript must agree: the exporter writes `web/src/scores.fixture.json` from the same rounded inputs and `npm run test:scores` (part of the build) compares balance, total sharpness and playability to 1e-9.
- **Scores** use the definitions in `sharpness.md`: balance from the root eval, P = H(B, 1 − S). The constants live in one place in the exporter, and the page shows which definition the data was built with.
- **FEN:** computed in the browser (`startFen`, always `KQkq`, checked against `build_dfrc_board(...).fen()` by the sibling fixture).
- **Output:** `web/public/data/{positions,first-page,meta}.json`, written with msgspec. For about 50,000 positions and more this becomes a binary format (roadmap).
- **Tests:** export from real result files in a temp folder, with no mocks. They cover: one row per id, the largest-config rule, the run table and run indices, rounding and null handling of `sw`/`sb`, root-only trees, the first page equal to the top 25 of the full table, and the score fixture.

### 2. The page: new app in `web/`, copying magsim's stack and folder layout

- `web/` is the only frontend. The old `frontend/` (local sharpness tree viewer) and its FastAPI backend (`src/dfrc_analysis/web/app.py`, `dto.py`, `__main__.py`, `tests/test_web_api.py`, the `web` dependency group and `web-*` poe tasks) are deleted (owner decision 2026-12-15). `loader.py` stays, it is used by the run tool, the k/d study and tests. Variant comparison stays available through `poe scorecard` and `poe kd-study`.
- **Table** (`@tanstack/react-table` v9, adapted from magsim's `DataTable`):
  - sorting, paging, global search (id or setup string);
  - column filters: symmetry type, run/config, and ranges for root eval, balance, sharpness and playability;
  - the standard position (518) is highlighted as a reference;
  - a column picker hides less important columns on narrow screens.
- **Detail panel:**
  - Lichess analysis embed for the selected position, plus a button "Open on Lichess";
  - setups, root eval, scores, run/config/engine/date;
  - **Siblings:** all 4 or 8 members with their operation code (`---` … `SWB`) and operation name, whether each is analysed and its playability; clicking one selects it. The family is computed in TypeScript from the id, mirroring `siblings.py`, with no extra data.
- **URL state:** `?id=518` plus the filters, so positions can be shared.
- **Glossary:** a modal, taken from the glossary in `positions.md` and the plain-words sections in `sharpness.md`.
- **Theme:** light and dark like magsim.

### 3. Deployment

- `.github/workflows/deploy-web.yml`, modelled on magsim: `uv sync`, `poe web-export`, `npm ci`, `npm run build`, upload `web/dist` to Pages.
- I write the workflow but don't push or enable it. Turning on Pages and merging stay with you.

## Open points to verify during the build

- **Lichess embed and Chess960:** whether `lichess.org/embed/analysis` accepts a Chess960 FEN with castling rights (X-FEN or Shredder), or needs a variant parameter. Fallback: a link to `lichess.org/analysis/chess960/<fen>`, with the embed only where it works.
- **Sibling ids in TypeScript:** must match `siblings.py`. Test: the exporter writes a small fixture of ids and expected groups, and a TS check run during the build compares against it.

## Out of scope tonight

- the sibling-aware distance and `--complete-siblings-of` (roadmap, with the pool picker);
- data analysis (2.2), the pool picker (2.3), HumanEval and the tournament cycle score;
- full-space data formats.

## Order of work

1. Exporter and its tests.
2. Scaffold `web/` (package.json from magsim, `npm install`).
3. Table, filters, URL state.
4. Detail panel with the Lichess embed and siblings.
5. Glossary, theme, workflow.
6. Checks: `pytest`, `ruff`, `npm run build`; a final export over whatever the overnight run has finished; a summary in the morning.
