# Results without castling rights

Every analysis before 2026-12-15 used starting positions without castling rights (FEN castling field `-`), so neither python-chess nor Stockfish ever considered castling. These results measure "DFRC without castling", not DFRC. Fixed in `build_dfrc_board` on 2026-12-15.

Kept for comparison only (e.g. how much castling changes evals). They live outside `analysis/` and `runs/`, so they are not loaded by the viewer and do not count as already analysed.

| Folder | Positions | What it was |
|---|---|---|
| `legacy-xs` | 73 | original XS analyses (ids corrected 2026-12-14) |
| `bench-2026-12-14-*` | 4 × 6 | batch vs single engine benchmark |
| `s2-pilot` | 5 | first S2 run with the run tool |
| `s2-night1` | 420 of 700 | first large diverse S2 sample (stopped) |
