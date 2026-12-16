# Candidates Best-N ATPR tracker

Original spec (verbatim, not edited): [candidates-atpr-handoff.md](candidates-atpr-handoff.md). Plan and status: [roadmap.md](roadmap.md), section 1. Where this document and the handoff differ, this document wins; the differences are listed under "Decisions".

## Decisions (project owner, 2026-12-15)

The goal is a continuous weekly rating, not only the qualification cutoff.

1. **Time weighting replaces the Year 1 / Year 2 split.** With age in days, `window = window_months * 30.4375` and `tail = tail_months * 30.4375`:
   `w(age) = 1` for `age <= window`, linear from 1 to 0 over `tail`, and 0 beyond `window + tail`.
   `effective = R0 + w * (ATPR - R0)`. Best-k selects on `effective`, and the score is the mean of the k slots' effective values (unfilled slots still use the baseline). Defaults: window 12 months, tail 6 months.
   - Why a tail: a weekly continuous rating must still capture less active players. Without a tail, an event dropping out at the 12-month mark makes the rating jump.
   - Why a hard full-weight window (no decay inside it): a hard 12-month cutoff matches FIDE's circuit precedent and the tournament calendar. Decay inside the window was rejected because it would push players to play right before the Candidates.
2. **Best k = 5** (was 6). Active top players play roughly 6 to 10 classical events a year and FIDE's circuit uses best 5 to 7. To be checked against real data: k should be fillable by about 80 % of the top 30 to 50 players.
3. **The older-period cap is optional.** `max_old` limits slots from events older than 365 days; 10 (the "off" value) means no cap. It exists so the original spec stays reproducible ("Original spec" preset: window 24, tail 0, k 6, max_old 2). The UI shows the weight per event (`100%`, `62% (tail)`) instead of Year pills. Drop reasons: outside window (w = 0), old-event cap, below top k, team event, min games, open floor, closed floor.
4. **Team events count by default** (changed 2026-12-15, see the decision log below; originally excluded). `parse_pgn.is_team_event` flags names containing Olympiad, Bundesliga, League, Liga, Team(s), Club Cup, 4NCL or the TWIC prefix `TCh-`, and tournaments where most games have an `EventType` tag starting with "team"; `event_overrides.json` can force either way. Records carry `team` (default false). The UI toggle `include_team` (URL `team=0` turns them off) applies to both the Best-k and the TPR 12m column.
5. **Presets.** "Proposed default": window 12, tail 6, k 5, d 2, R0 2600, min 1 open, floors 2500 (open) / 2650 (closed), alpha 0, team events included, no old-cap. "Strict cutoff (qualification day)": the same with tail 0. "Original spec": window 24, tail 0, k 6, max_old 2, min 2 open, floors 2600/2680, no team events. "No Guardrails" is adapted to window 24, tail 0, k 6, d 0, no old-cap, no open quota, flat 2600 floors (the original "raw Best-6"). "Strict Elite" keeps d 3, alpha 0.15, closed floor 2700 on top of the new default (so window 12, tail 6, k 5).
6. **Comparison columns.** "FIDE Elo" is sortable. "TPR 12m" is the naive pooled performance over all classical games of the last 365 days: total score and total games, opposition averaged weighted by games, `Delta(p)` without virtual draws and with p clamped to [0.01, 0.99]. It is `-` below 9 games, ignores the event floors, and follows the team toggle. "FIDE Circuit" shows the optional per-player `fide_circuit_points` from the data file when any player has it; it is not computed here. Sorting by a rated column (ATPR score aside) turns "#" into that column's rank (best first, ties share a rank, players without a value unranked) and adds "ATPR #" with the change (▲ = ATPR ranks the player higher); "vs Elo" was removed (2026-12-16). Column order: rank, player, ATPR score, TPR 12m, FIDE Elo, Events, FIDE Circuit, Avg opp. Settings are collapsed by default; "How ATPR works" explains the rules with the current values.

## Decision log

### 2026-12-15: team seasons, floors, GCL, split events

Measured on real TWIC data (top 50 players, last 18 months): 47 % of their events are team events, so excluding them hid almost half of the play.

- **Team events count by default (`include_team = True`).** League seasons (Bundesliga, TCh-CZE Extraliga, TCh-FRA Top 16, TCh-TUR Super League, TCh-ESP Div Honor, ...) arrived as many 1-3 game events, one per weekend or venue, so none reached `min_games`. `group_tournaments` now pools tournaments flagged by `is_team_event` by normalized event name only (site ignored; see the league stage entry below), clustering with a 120-day gap, so one league season is one tournament and a later season of the same name stays separate. A player's games in the season form one performance (games, score, average opponent). Pooled seasons pass on their own merit: 26 of 69 top-50 Bundesliga player-seasons reach 7+ games, with average opposition around 2535 to 2655. They are format "open" (they fail the closed heuristics: few players or low round-robin ratio), so the open floor applies. Olympiad, European Teams and Club Cup are single-site and unchanged. Team detection runs per site/date tournament before pooling, by name or by majority `EventType`; a `team` override in `event_overrides.json` only changes the flag of the final tournament id, it does not change the pooling.
- **New floors and quota: open 2500, closed 2650, min 1 open slot.** US Championship (2675-2679 vs closed floor 2680) and Grand Swiss (2586 vs open floor 2600) missed by a hair. "Original spec" keeps 2600/2680, min 2 open and no team events.
- **Global Chess League is excluded as fast play.** `FAST_EVENT` matches "GCL" and "Global Chess League" (TWIC: "TechM GCL 2026", "TechM GCL Final 2025"); it is rapid.
- **Split sub-events are merged.** Biel's GM tournament arrives as "59th Biel GMT Classical" (5 games) plus "59th Biel GMT Cl Final" (3 games) at the same site, 3 days apart. After grouping, two non-team tournaments at the same site are merged when their date ranges overlap or are at most 4 days apart and at least 75 % of the smaller one's players also play in the larger one. A parallel open at the same site (different players) stays separate. The merged tournament keeps the larger one's id and name.

- **League stages are pooled into one season.** Real data splits one league season into stages with different names, so no stage reached 7 games: French Top 16 ("TCh-FRA Top 16 GpA/GpB/Haute/Basse 2026"; Vachier-Lagrave played 5 + 4 games) and the Chinese league ("CHN League Division A Pt1/Pt2", "CHN Div A Relegation", "TCh-CHN DivA Finals/Standard"; Yu Yangyi played 4 + 3 + 4). `parse_pgn.season_key` normalizes the event name, strips stage words as whole words (pt1, pt2, part, stage, gpa, gpb, group a/b, haute, basse, final(s), relegation, playoff(s), standard) and applies the `SEASON_ALIASES` table (tracked in git, not `event_overrides.json`) that maps the Chinese variants ("chn div a", "tch chn diva") to "chn league division a". A non-team stage whose key equals a team league key (e.g. "CHN Div A Relegation") is pooled too; events outside a team league, such as an open named "... Final", are untouched. Seasons are split at a gap of more than 120 days (`TEAM_SEASON_GAP_DAYS`, was 90: the Chinese league pauses about 100 days between Pt1 and Pt2/Finals; separate seasons are at least about 5 months apart). Bundesliga names carry the season ("Bundesliga 2025-26" keeps "26" after the year is stripped), so Bundesliga seasons stay separate by name as well. The pooled season is named after its stage with the most games. TWIC may lack some Chinese league rounds (unverified), so such seasons can still fall short of 7 games.
- **The UI explains missed hurdles.** Records carry `pooled` (number of source events, default 1) and `parts` (distinct source event names when more than one); both are omitted from the JSON when default. The player drawer lists all tournaments in the data range, newest first, as Counted (with explicit empty slots), Eligible but not in top k, Ineligible (with the numbers, e.g. "Open floor 2500 — field 2495 (−5)", "6 of 7 games") and a collapsed Outside window. The leaderboard shows the main reason next to "Counted x/k" when slots are empty (e.g. "3/5 · 4× < 7 games", or "few events").

## Classical filter

Per game, before grouping (`parse_pgn.is_excluded_game`): drop events named 9LX, Freestyle, Fischer Random, 960, Clutch, Esports, Speedchess, Titled Tue, Bullet, Blitz, Rapid, Armageddon, Tiebreak, Online, GCL / Global Chess League, "Bl" or "Rap" (TWIC abbreviations), and games whose Site contains the word "INT", chess.com, lichess or Online.

Per tournament, after grouping (`parse_pgn.is_classical_tournament`):

- If most games have a parsable `TimeControl` (`base_minutes` handles seconds, minutes and free text), the tournament is classical iff most of those games have a base time of at least 60 minutes (FIDE standard).
- Otherwise (TWIC only has `TimeControl` from issue 1662 on): classical iff no player plays more than 2 games on one date in that tournament. Validated on issues 1662-1675, where `TimeControl` is known: it keeps 99.7 % of classical games and wrongly keeps 2.3 % of fast games, mostly 45-minute youth events.

## What exists

- `src/candidates/`: Python package (`models`, `scoring`, `parse_pgn`, `build_dataset`, `ingest_twic`, `ingest_fide`, `cache`).
- `web/candidates/index.html` + `web/src/candidates/`: second Vite page, served at `candidates/` (not linked from the explorer).
- `web/public/candidates/performances.json`: **fixture** (`"fixture": true`), fictional players "Player A".."Player L" with fide ids `900001`..`900012` and federation `XXX`. The UI shows a notice while this flag is set. The real pipeline output replaces this file and omits the flag (or sets it to false).
- `tests/fixtures/candidates_parity.json`: performances plus expected scores (`cases`) and expected pooled TPRs (`tpr_cases`). Asserted by `tests/test_candidates_scoring.py` (Python) and `web/scripts/check-candidates.ts` (TypeScript, runs in `npm run build`), so both sides stay pinned to the same numbers (tolerance 0.01). Param keys in the fixture are the Python `Params` field names.

## Data contract

`web/public/candidates/performances.json`, defined by `src/candidates/models.py` (`Dataset`, `PlayerInfo`, `PerformanceRecord`) and `web/src/candidates/types.ts`. Fields as in section 4 of the handoff spec, plus:

- top-level optional `fixture` flag;
- per player, optional `fide_circuit_points` (float or null);
- per performance, `team` (bool, default false); `tar` and `max_fed_share` may be `null`; optional `pooled` (int, source events pooled or merged, default 1) and `parts` (list of distinct source event names when more than one). Default values are omitted when the file is written.

The dataset holds 36 months of games (the widest window 24 plus tail 12 the sliders allow); `window_end` is the "as of" date.

## Run

```bash
uv run pytest tests/test_candidates_scoring.py tests/test_candidates_parsing.py
cd web && npm run test:candidates   # parity check only
cd web && npm run build             # siblings check, parity check, tsc, vite build (both pages)
uv run poe web-dev                  # explorer; open /candidates/ on the dev server for the tracker
```

Pipeline (needs network, run only with approval; TWIC and FIDE are third-party sites):

```bash
uv run poe candidates-ingest-twic <latest-issue-number>   # last 156 issues (3 years), cached in data/candidates/twic/
uv run poe candidates-ingest-fide <YYYY-MM>               # standard rating list, cached in data/candidates/fide/
uv run poe candidates-build                               # writes web/public/candidates/performances.json
```

`data/candidates/manifest.json` (tracked in git) records ingested TWIC issues and the FIDE list month; downloaded files are gitignored. The client sends the User-Agent `dfrc-explorer`, uses a 60 s timeout, backs off exponentially, and pauses 2 s between TWIC downloads.

Optional `data/candidates/event_overrides.json`: `{"formats": {"<tournament_id>": "open" | "closed"}, "team": {"<tournament_id>": true | false}}` to override the format and team heuristics.

## Open items

- Real data needs the TWIC and FIDE downloads (not run yet). Check the FIDE list URL in `ingest_fide.py` and the TWIC issue-to-date mapping (the latest issue number is a manual argument).
- Check k = 5 against real data (fillable by about 80 % of the top 30 to 50 players).
- `fide_circuit_points` has to be sourced separately; the pipeline does not write it.
- Header-only PGN: TWIC games without `WhiteFideId`/`BlackFideId` are ignored; opponents without a header Elo are skipped for that player's games/avg opposition.
- Tournament grouping merges games of the same normalized event name and site with gaps of up to 10 days (team seasons: event name only, gaps up to 90 days; split sub-events at one site are merged, see the decision log); the open/closed and team heuristics are in `parse_pgn`. Edge cases go in the overrides file.
- Tournament `tar` is the mean header Elo of the field, not the FIDE TAR; `max_fed_share` is computed but not yet used by the UI (anti-farming filter).
- GitHub Actions (weekly update, CI) from the spec's milestone 4 are not set up.
- Fixture data should be replaced before this page is linked from anywhere.
