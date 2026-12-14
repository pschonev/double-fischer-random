# Technical Handoff: Candidates Best-N ATPR Qualification Tracker

> Original handoff spec as provided by the project owner on 2026-12-14, stored verbatim. Deviations decided since then are listed in `roadmap.md`, section 1. The most important one: use `niquests` and `msgspec` instead of `httpx` and `pydantic`, per the project's Python guidelines.

## 1. Objective
Build a zero-backend static web application hosted on GitHub Pages that calculates and visualizes an alternative FIDE Candidates qualification leaderboard based on **Best-N Adjusted Tournament Performance Rating (ATPR)** over a rolling 24-month window.

A weekly GitHub Actions Python pipeline ingests public OTB chess tournament data and outputs a compact static JSON dataset. The frontend loads that JSON and executes the Best-N + shrinkage aggregation client-side so users can interactively tweak parameters and compare models live.

---

## 2. Tech Stack & Repository Layout
- **Data Pipeline:** Python 3.12+, `uv` (or `pip`), `httpx`, `pydantic` (v2), `pytest`.
- **Frontend:** Vite + TypeScript (or vanilla ES modules + Tailwind/CSS), deployed to GitHub Pages from `dist/` or `docs/`.
- **Automation:** GitHub Actions (`.github/workflows/update-data.yml`) on a weekly cron (`0 6 * * 2`, Tuesday 06:00 UTC after Monday TWIC releases).

```text
.
├── pipeline/
│   ├── ingest_twic.py          # Download & cache weekly TWIC PGN zips
│   ├── ingest_fide.py          # Download monthly FIDE standard XML rating list
│   ├── parse_pgn.py            # Fast header-only PGN parser (no move parsing)
│   ├── build_dataset.py        # Group tournaments, filter classical, emit JSON
│   ├── scoring.py              # Reference Python ATPR & Best-N engine (for tests)
│   └── models.py               # Pydantic schemas
├── tests/
│   ├── test_scoring.py         # Unit tests for TPR, shrinkage, slot caps, edge cases
│   └── test_parsing.py         # Header parsing, rapid/blitz filtering, section splitting
├── web/                        # Static frontend (Vite + TS)
│   ├── src/
│   │   ├── scoring.ts          # Client-side mirror of pipeline/scoring.py
│   │   ├── App.tsx / main.ts   # Leaderboard, expandable breakdowns, parameter sliders
│   │   └── types.ts            # Shared JSON contract types
│   └── public/data/
│       └── performances.json   # Generated artifact consumed by frontend
├── data/                       # Cached raw files (gitignored except state manifest)
│   └── manifest.json           # Tracks last ingested TWIC issue & FIDE list month
└── .github/workflows/
    ├── update-data.yml         # Weekly ETL -> commit updated JSON -> deploy Pages
    └── ci.yml                  # Run pytest + frontend build on PRs
```

---

## 3. Data Ingestion & Normalization

### 3.1 Sources
1. **Games (Primary):** The Week in Chess (TWIC) weekly PGN zips (`https://theweekinchess.com/zips/twic{issue}g.zip`).
   - Cache ingested issue numbers in `data/manifest.json` so historical zips are fetched once.
   - Respectful fetching: single-threaded or low concurrency, custom `User-Agent`, exponential backoff.
   - Parse **PGN headers only** (`Event`, `Site`, `Date`, `Round`, `White`, `Black`, `Result`, `WhiteElo`, `BlackElo`, `WhiteFideId`, `BlackFideId`, `TimeControl`). Never parse move text.
2. **Player Metadata:** Monthly FIDE Standard XML list (`https://ratings.fide.com/download_lists.phtml`).
   - Extract `fideid`, `name`, `country`, `title`, `rating` (standard).
   - Use this to normalize names, populate current Elo, and restrict output to active contenders (e.g., players with standard rating >= 2600 or at least one qualifying event).

### 3.2 Filtering & Tournament Grouping
- **Classical-only filter:** Exclude games/events matching rapid, blitz, bullet, armageddon, freestyle/960, or fast-classical keywords (`rapid`, `blitz`, `armageddon`, `tiebreak`, `tb`, `bullet`, `960`, `freestyle`, `fast classical`) in `Event` or `TimeControl` headers (where base time < 60 min if `TimeControl` is present).
- **Tournament identity:** Group games into tournament instances using `(normalized_event_name, site, year_month_bucket)` while merging multi-week events that span a month boundary.
- **Format heuristic (`open` vs `closed`):**
  - Classify as `closed` if distinct players <= 16 and games per player ≈ players - 1 (single/double round-robin), or if `Event` contains closed-event markers (`Masters`, `Superbet`, `Sinquefield`, `Norway Chess`, `Candidates`, `Wijk aan Zee`, `Tata Steel`).
  - Classify as `open` if distinct players >= 30 (Swiss open).
  - Allow a manual override file `pipeline/event_overrides.json` for edge cases and federation-diversity checks.
- **Federation diversity:** Compute `max_fed_share` (largest fraction of a player's opponents from a single federation) to support anti-farming filters.

---

## 4. Static JSON Data Contract (`performances.json`)
Python precomputes per-player, per-tournament raw statistics; the browser runs all filtering, shrinkage, and Best-N aggregation dynamically.

```json
{
  "generated_at": "2026-12-12T12:00:00Z",
  "window_start": "2024-12-12",
  "window_end": "2026-12-12",
  "players": {
    "1503014": {
      "name": "Carlsen, Magnus",
      "fed": "NOR",
      "title": "GM",
      "fide_elo": 2823
    }
  },
  "performances": [
    {
      "fide_id": "1503014",
      "tournament_id": "tata-steel-masters-2026-01",
      "event_name": "Tata Steel Masters 2026",
      "end_date": "2026-02-01",
      "format": "closed",
      "games": 13,
      "score": 8.5,
      "avg_opp_rating": 2748.2,
      "tar": 2751.0,
      "max_fed_share": 0.23
    }
  ]
}
```

---

## 5. Mathematical Specification

### 5.1 Logistic TPR & Universal Bayesian Shrinkage (ATPR)
For each performance with real games $N$, score $S$, and average opponent rating $\bar{R}_{\text{opp}}$, given virtual draws $d$ (default `2`) at universal anchor rating $R_0$ (default `2600`):

$$N_{\text{eff}} = N + d, \quad S_{\text{eff}} = S + 0.5 d, \quad p = \frac{S_{\text{eff}}}{N_{\text{eff}}}$$

$$\bar{R}_{\text{eff}} = \frac{N \cdot \bar{R}_{\text{opp}} + d \cdot R_0}{N_{\text{eff}}}$$

Compute logistic rating difference $\Delta(p) = -400 \log_{10}\left(\frac{1}{p} - 1\right)$.
- Because $d \ge 1$ guarantees $0 < p < 1$, extreme 0% or 100% real scores never diverge. If the user sets $d = 0$, clamp $p \in [0.01, 0.99]$ or use FIDE's $\pm 800$ convention.
- Optional bounded TAR bonus:

$$\text{ATPR} = \bar{R}_{\text{eff}} + \Delta(p) + \alpha \cdot \max(0, \text{TAR} - 2650)$$

Default $\alpha = 0.0$ (slider range `0.0` to `0.30`).

### 5.2 Eligibility & Best-N Aggregation (Default Parameters)
1. **Window split:**
   - `Year 2`: `end_date` within `[window_end - 365d, window_end]`
   - `Year 1`: `end_date` within `[window_end - 730d, window_end - 365d)`
2. **Event eligibility filter:**
   - `games >= min_games` (default `7`)
   - If `format == "open"`: `avg_opp_rating >= open_floor` (default `2600`)
   - If `format == "closed"`: `avg_opp_rating >= closed_floor` (default `2680`)
3. **Slot selection (Constrained Best-k, default `k = 6`):**
   - Select up to `k` eligible performances maximizing total ATPR subject to:
     - At most `max_year1_slots` (default `2`) from Year 1.
     - At least `min_open_slots` (default `2`) with `format == "open"` (if the player has fewer open events than required, reserve those missing slots as baseline rather than letting closed events overwrite them).
   - Fill any unfilled slots up to `k` with `baseline_rating` (default `2500`).
   - Final Qualification Score = mean of the `k` slots.

---

## 6. Frontend UX Requirements
- **Leaderboard Table:** Rank, Player (with title & fed), Current FIDE Elo, Qualification Score (ATPR), Counted Events (`e.g. 6/6`), Avg Opposition of Counted Events, and Rank Delta vs. FIDE Elo list.
- **Expandable Player Drawer:** Clicking a row displays two lists:
  1. **Counted Events** (with Year 1/2 pill, Open/Closed pill, `score/games`, `avg_opp_rating`, Raw TPR, ATPR).
  2. **Dropped / Ineligible Events** (with reason tag, e.g., `Below Top 6`, `Year-1 Cap`, `< 7 games`, `Closed < 2680`).
- **Interactive Control Panel:** Sliders/inputs for `k` (4–10), virtual draws `d` (0–5), anchor `R_0` (2300–2700), `max_year1_slots` (0–6), `min_open_slots` (0–4), `open_floor` (2500–2700), `closed_floor` (2600–2750), and `alpha` (0.0–0.3).
- **Model Presets:**
  - `Proposed Default` (Best-6, $d=2$, $R_0=2600$, max 2 Year-1, min 2 Open, 2600/2680 floors)
  - `No Guardrails (Raw Best-6)` ($d=0$, no Year-1 cap, no open quota, flat 2600 floor)
  - `Strict Elite` (Best-6, $d=3$, $\alpha=0.15$, 2700 closed floor)

---

## 7. Implementation Milestones & Acceptance Criteria
1. **Milestone 1 (Ingestion & Parsing):** Script fetches the last 104 TWIC issues + latest FIDE XML, parses headers in < 60s locally, filters out rapid/blitz, and outputs valid `performances.json`.
2. **Milestone 2 (Scoring Engine & Parity):** Implement `pipeline/scoring.py` and `web/src/scoring.ts`. Add unit tests covering:
   - 100% and 0% tournament scores (no NaN/Infinity).
   - Constrained slot selection (Year-1 cap + reserved open slots + 2500 baseline fill).
   - Exact numerical parity (< `0.01` Elo diff) between Python and TypeScript outputs on a fixture dataset.
3. **Milestone 3 (Frontend UI):** Static app renders leaderboard, expandable breakdowns, search/federation filter, and live sliders with < 50ms recomputation time.
4. **Milestone 4 (CI/CD):** GitHub Actions runs tests on PRs, updates `performances.json` weekly, and publishes to GitHub Pages cleanly.
