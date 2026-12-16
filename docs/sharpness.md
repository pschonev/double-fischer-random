# Sharpness and playability: definition notes

Working document. It records the principles we agreed on, the requirements derived from them, what the code does today, where it falls short, and the open questions. Update it whenever a decision is made.

## 0. Purpose

The scores exist to select among the 960 x 960 asymmetric DFRC starting positions:

1. **Filter**: discard positions that are not really playable and collect many positions that "work just as well as the standard chess position" (DFRC id (518, 518)).
2. **Refine** (later): pick the best of the playable set for a tournament pool.

Consequences:

- Scores are **absolute**, defined for one position at a time from fixed, judgement-based constants. Never calibrate to the data currently loaded (no median or percentile fitting except as a diagnostic).
- Step 1 needs a dependable veto at the sharp end and cutoffs for pass and fail. The natural bar is the standard position's own balance, sharpness and playability, which still has to be analysed with the same pipeline.
- Step 2 needs resolution among positions that all pass. With top-5 moves over three plies, every position whose five moves are all playable saturates near sharpness 0, so such positions tie. A wider or deeper tree or an additional measure may be needed for ranking.

Code: `src/dfrc_analysis/sharpness/` (pure), `src/dfrc_analysis/web/` (loader and static export), `web/` (explorer page). Compare variants with `uv run poe scorecard` and `uv run poe kd-study`; build the explorer data with `uv run poe web-export`.

## 1. Vocabulary

- **Balance**: how close the root eval is to equal. Score in [0, 1], 1 = balanced.
- **Sharpness**: how narrow the path through the opening is. Raw value, higher = sharper = worse for playability.
- **Sharp score (forgiveness)**: sharpness rescaled to [0, 1], 1 = forgiving. Needed so it can be combined with balance.
- **Playability**: harmonic mean of balance and the sharp score. 0 when a position has no sharpness value (root not expanded).
- **Playable move / line**: a move (line) that keeps the position inside the balanced band. The band is a user-defined constant, like the +-0.3 pawn idea for balance. Nothing here is objectively "right"; every threshold encodes what we consider playable.
- **Tree facts**: analysis tree, `k` best moves per ply (multipv), `d` plies deep. Current XS config: k = 5, d = 3 (156 nodes when nothing is pruned).
- **Loss**: how much worse a move is than the best sibling for the side moving. Node evals are White-POV centipawns; a child's eval is the position after the move. At an even depth White moves and loses `parent - child`; at an odd depth Black moves and loses `child - parent`.

### 1.1 k, d and the effective branching factor

- Playable lines multiply along depth. A tree with 2 playable replies at every one of 3 plies has 8 playable lines, but never fewer than 2 options at any ply. Counting lines alone therefore depends on depth.
- A depth-independent summary is the effective branching factor `b = L^(1/d)`, with `L` the number of playable lines, so `b` is in [1, k]. `b = 1` means a single line, `b = k` means everything is playable.
- Candidate non-linear mapping (steep near 1, flat near k): `sharpness = (1/b - 1/k) / (1 - 1/k)`. For k = 5 this gives b=1 -> 1.00, b=2 -> 0.375, b=3 -> 0.17, b=4 -> 0.06, b=5 -> 0. Logarithmic alternative: `1 - ln(b)/ln(k)` (gentler: b=2 -> 0.57).
- Top-k is censored: if all k moves are playable we cannot tell whether move k+1 is too. The score saturates at "everything playable".

## 2. Requirements

Principles from the project owner:

- **P1. All analysed lines balanced -> sharpness close to 0.** If every one of the top-k moves, down to the deepest analysed ply, stays inside the balanced band (e.g. +-0.3), the position is forgiving. How close to 0 "close" is depends on k and d, so the measure must be normalised for them.
- **P2. Exactly one playable line -> sharpness 1.0**, even for a few plies of depth. Exception: the line may be trivial, because the move is forced, or it is the only sensible move since every alternative is a huge blunder (for example dropping a pawn on move 1). Trivial lines must not count as sharp.
- **P3. Everything in between is definition, and must not be linear.** Gaining a second playable line is very impactful. Going from 50 to 51 playable lines is irrelevant. The score should be steep near one line and flat for many.
- **P4. Thresholds are deliberately user-defined**, for balance and for sharpness. Sharpness must be scaled so that it contributes about as much to playability as balance does, and gives a sensible basis for the harmonic mean.

Earlier notes that still hold:

- Prefer win probability over centipawn loss, so we do not hand-tune cp thresholds everywhere.
- White and black are scored separately, then combined (harmonic mean, or the worse of the two).
- Judge each node individually, not whole layers (a node with five replies, four of which are forced, differs from five open replies).
- Early sharpness is worse than late sharpness.
- Forced and obvious moves (check evasions, recaptures) must not inflate sharpness.

| ID | Requirement | In plain words | Metric | Target | Measurable on synthetic? |
|---|---|---|---|---|---|
| R1 | Scores in [0,1] | The score is always a proper percentage | min and max of white, black, total over all scenarios and populations | inside [0, 1] | yes |
| R2 | All top-k playable -> ~0 | If every sensible move is fine, nothing is sharp | max total for losses (0,5,10,15,20) at every ply, d = 2..5 | <= 0.05 | yes |
| R3 | One real playable line -> 1 | If only one move works, it is sharp | min total for one good move and four alternatives losing 100, 120, 150 | >= 0.95 | yes |
| R4 | Trivial lines not sharp | A forced or obvious move is not a hard decision | max total for a forced tree and for one good + four -400 | <= 0.05 | yes |
| R5 | Second option matters most | The first alternative is the big relief | s(n) for n = 1..5 playable moves non-increasing, (s1-s2)/(s4-s5) | >= 3 | yes |
| R6 | More playable never sharper | Fixing a bad alternative cannot make that decision sharper | share of edits (one mistake made playable) that raise the edited node's own sharpness; whole-tree rise is reported | 0 | yes |
| R7 | Smooth | A tiny eval change never flips the score | max change of total per 1 cp, sweep of alternative loss 0..400 | <= 0.05 | yes |
| R8 | Per-node judgement | Each narrow spot counts on its own | black score strictly increasing in the number of narrow nodes | strictly increasing | yes |
| R9 | Early narrowness weighs more | A narrow first move is worse than a narrow move later | white(narrow at ply 1) vs white(narrow at one ply-3 node) | early > late | yes |
| R10 | Depth independence | The same structure scores the same at any depth | spread of total over d = 2..5 | <= 0.02 | yes |
| R11 | Colour symmetry | White and Black are treated alike | difference between a spec and its colour-swapped mirror | <= 0.02 | yes |
| R12 | Signal | Harder positions score higher | Spearman of total vs hidden difficulty, generators `gap` and `count` (`mixed` is report only) | min >= 0.8 | yes |
| R13 | Noise robustness | Small engine wobble does not reshuffle positions | Spearman clean vs noisy (sigma 20 cp); worst sd over 100 noisy copies | >= 0.95 and <= 0.20 | yes |
| R14 | Resolution among good positions | Good positions still differ | share with total <= 0.02; IQR of totals <= 0.3 | report only | yes |
| R15 | Relative judgement | A move is judged by what it loses, not where the eval lands | max spread of total over eval offsets -45..45 | <= 0.02 | yes |
| R16 | Nobody is perfect | Every considered move can be played, worse moves less often | share of unreachable considered moves; order of choice probabilities | 0 and ordered | yes |
| R17 | Scale comparable to balance | Sharpness and balance pull equally on playability | distribution of sharp score vs balance score on real positions | similar distributions | no, real data |
| R18 | Sufficient k and d | The tree is big enough to rank positions as a deeper one would | Spearman and pass/fail agreement of truncated vs reference trees | e.g. >= 0.9 and >= 95% | partly (section 7) |
| R19 | Engine noise | Re-running the engine gives the same verdict | score change between Stockfish depths and reruns | small | no, real data |

R1 to R16 are in `CRITERIA` (`criteria.py`) and run by the scorecard (section 6). R17 to R19 are documented only.

### 2.1 Requirements explained

**R1 Scores stay between 0 and 1.** A sharpness of 130% would make no sense. Every number we show, for White, for Black and for the whole position, must be a share between nothing and everything.

**R2 If everything is playable, nothing is sharp.** Picture a quiet opening where all five candidate moves keep the game level. You can play any of them and sleep well. The score should be close to zero.

**R3 One real playable line is sharp.** Imagine a position where one move holds the balance and every other move loses a pawn or more. You must find the one move, move after move. That is the sharpest kind of position and should score near the top.

**R4 Trivial lines are not sharp.** If you have only one legal move, or every alternative throws away a queen, there is no decision to make. Escaping check with the only legal move is not "sharp play", it is paperwork. Such nodes must not push the score up.

**R5 The second option matters most.** Going from one good move to two is a big relief: you no longer have to find the single right move. Going from 50 good moves to 51 changes nothing. So the score should drop a lot at first and then barely move.

**R6 More playable moves never make that decision sharper.** If a bad alternative becomes a fine move, the player has more room, not less, so the decision where it happened must not get sharper. We check this on the edited node alone. The whole tree can legitimately rise: a newly playable line can lead somewhere sharper further down, and then the extra room at this node is paid for later. That whole-tree rise is reported in the detail text, not failed.

**R7 Smooth, no cliffs.** A move that loses 199 centipawns and a move that loses 200 are practically the same move. The score of the position must not jump from "razor sharp" to "completely relaxed" because of one centipawn of engine noise.

**R8 Every node is judged on its own.** A position where one of five replies is a narrow spot is different from one where all five are. Averaging over whole layers would hide that, so the score must grow with each additional narrow spot.

**R9 Early narrowness weighs more.** If your very first move must be exactly right, a bad guess ruins the whole game. If the only narrow spot comes three moves later, you have had time to settle in. So one narrow node at the start counts more than one narrow node later.

**R10 Depth does not change the verdict.** A position where you always have two good moves is equally forgiving whether we look three plies ahead or five. Looking deeper should refine the score, not move it.

**R11 White and Black are equal.** If we swap the colours of a position, we should get the same numbers with the colours swapped. The score must not secretly favour one side.

**R12 The score carries signal.** If we build positions whose true difficulty we know, the score should put them in the right order. Otherwise it measures something other than sharpness. Only the `gap` and `count` generators are graded. The `mixed` generator is shown for information: it adds forced moves and huge blunders, which lower sharpness by design (R4), so its hidden difficulty is not a fair ground truth.

**R13 Small engine noise must not matter.** Stockfish evals wobble by a few centipawns between runs and depths. The ranking of positions should survive that (rank stability at least 0.95), and a single position's score should not swing wildly (standard deviation at most 0.20 in the worst scenario; scenarios sit near the edge of the playable band, where a 20 cp wobble legitimately moves a move in or out of play). A position should not be sharp today and fine tomorrow.

**R14 Good positions still need to be told apart.** If thousands of positions all score exactly zero, we cannot pick the best ones for a tournament. This requirement is reported, not graded: we want to know how many positions tie at the bottom and how much spread the rest has.

**R15 Judge a move by what it loses, not where it ends up.** Suppose Black is slightly worse and plays a move that gives away another pawn. That is a big mistake, even if the position ends near equal. And a move that costs 10 centipawns for the side that is already clearly ahead is almost free. Whether a move is a mistake depends on the best alternative, not on the absolute eval.

**R16 Nobody is perfect.** Real players sometimes pick the second-best move, and occasionally a poor one. A model that says "nobody ever plays a move that loses a pawn" makes every blunder invisible. Every considered move should have some chance of being played, with worse moves less likely than better ones.

**R17 Same scale as balance.** Playability combines balance and sharpness with a harmonic mean, which follows the smaller number. If sharpness is almost always near 1 and balance is spread out, balance decides everything. The two should vary over a similar range on real positions, so both matter.

**R18 Enough moves and enough depth.** Looking at five moves for three plies is cheap but may miss what a wider and deeper search would see. We need to know how small the tree can be before the ranking of positions starts to change. Section 7 describes the study.

**R19 Engine noise on real data.** Stockfish at depth 20 and at depth 30 can disagree by a few centipawns, and the answer also depends on how many moves we ask for at once. We need to measure how much the score moves between runs before we trust small differences.

## 3. Variants and their components

Code: `registry.py`, `variants.py`.

| Component | `count_v1` | `regret` | `playable_lines` | `relative_lines` |
|---|---|---|---|---|
| Node or band measure | node counts as balanced if `abs(eval) <= threshold` (absolute, hard cut) | mean expected-score gap to the best sibling (relative) | playable weight `w = ramp(abs(eval), 30, 100)` (absolute, smooth), effective count `n = sum w` | playable weight `w = ramp(loss, 30 cp, 100 cp)` on the expected-score loss against the best sibling (relative, smooth), effective count `n = sum w` |
| Triviality | none | forced node (1 legal move) has zero regret, new-format data only | forced, or `1 - ramp(gap best vs 2nd, 100, 200)` | per-alternative real-option weight `r = ramp(loss, 150 cp, 350 cp)`: obvious blunders drop out of the option count `m = sum r`; decision weight `min(max(m - 1, 0), 1)`, 0 for forced nodes |
| Reach | none, all nodes count equally | softmax of expected score (tau 0.05) | proportional to playable weight; zero for any move at or beyond 100 cp absolute | softmax over loss with tau 40 cp; never reaches 0 |
| Aggregation | share of balanced nodes vs the maximum node count per colour; count at or below the minimum -> 1.0 | reach-weighted average per colour | reach x (1 - triviality) weighted average of node sharpness per colour; trivial nodes excluded | reach x decision weight x node sharpness, divided by total reach per colour; forced and obvious nodes count as 0 |
| Colour combine | harmonic mean of headroom | harmonic (default), worst, mean | harmonic (default), worst, mean | harmonic (default), worst, mean |
| Rescale | linear, cap 1 | viewer default cap 0.04 (linear or logistic) | linear, cap 1 | linear, cap 1 |

`line_traps` (section 4.3) uses the `relative_lines` node judgement with a stricter band (20/70 cp) and aggregates along lines instead of averaging; it is the explorer's default since 2026-12-15.

Notes on the existing variants:

- `count_v1` is also used by the DB pipeline (`analysis/eval.py`). It rates a forced tree 1.0 and is linear in node count (P3 fails).
- `regret` is viewer only. Its values stay tiny: a pawn-losing alternative (-100 cp) is only a ~0.09 gap in expected score. It rates -400 blunders sharpest.
- Scaling in the viewer: a ramp with anchors `good` and `cap` and a linear or logistic shape (the logistic shape equals the balance score's). The "suggest cap" button picks the cap so the median position scores 0.5. This is data-driven, not judgement-driven.
- Conversion rule of thumb (win-probability logistic 0.00368 per cp): near equality 1 cp is about 0.0009 expected score, so 0.04 of regret is about 43 cp.

## 4. Definitions

### 4.1 `playable_lines`

Let `r(x; a, b)` be a smooth step: 1 for `x <= a`, 0 for `x >= b`, logistic in between. All constants are viewer sliders.

```text
w_c   = r(|e_c|; 30, 100)                         (mate counts 0)
n_v   = sum of w_c over the m <= k = 5 best moves at node v
s_v   = 1                                  if n_v <= 1
        (1/n_v - 1/m) / (1 - 1/m)          otherwise
t_v   = 1                                  if v is forced
        1 - r(gap best vs 2nd; 100, 200)   otherwise
rho_root = 1,   rho_c = rho_v * w_c / sum of w over v's moves
S_X   = sum rho (1 - t) s / sum rho (1 - t)       over X's nodes (0 if all trivial)
S     = 1 - H(1 - S_W, 1 - S_B)                   H = harmonic mean
P     = H(B, 1 - S),   B = r(|e_root|; 0, 50)
```

In plain words: at every node where the side to move has a real choice, count how many of its best moves keep the position inside a soft band around equality. One such move is sharp, two is a lot less sharp, five is not sharp at all, and the drop is steepest between one and two. Nodes where the best move is forced or far ahead of the second best are left out. Each node is weighted by how likely the game is to get there, assuming players choose among playable moves in proportion to how playable they are. White and Black are averaged separately and then combined so the worse side dominates. Playability is the harmonic mean of the balance of the root and the forgiveness (1 minus sharpness).

Implementation detail: `trivial_mode = exclude` removes trivial nodes from the average (a fully trivial line scores 0.0); `zero` keeps them as 0 and dilutes.

### 4.2 `relative_lines`

Code: `relative.py`. All losses are in expected-score (win probability) units. A cp constant `c` converts with `es(c) = 1/(1 + exp(-0.00368 c)) - 0.5`, the expected-score loss of `c` cp at equality. `r(x; a, b)` is the same smooth step as above. Constants are viewer sliders.

```text
score_c = chooser's expected score after move c (mate = 0 or 1)
loss_c  = best score - score_c                     over the k = 5 best moves at node v
w_c     = r(loss_c; es(30), es(100))               playable weight
o_c     = r(loss_c; es(150), es(350))              real-option weight
n_v     = sum w_c,   m_v = sum o_c
s_v     = 1                                  if n_v <= 1
          (1/n_v - 1/m_v) / (1 - 1/m_v)      otherwise
d_v     = 0                                  if v is forced (1 legal move) or has one considered move
          clamp(m_v - 1, 0, 1)               otherwise
p_c     = exp(-loss_c / es(40)) / sum over v's moves     (softmax over loss)
rho_root = 1,   rho_c = rho_v * p_c
S_X     = sum rho d s / sum rho            over X's nodes with considered moves
S       = 1 - H(1 - S_W, 1 - S_B)          H = harmonic mean
```

In plain words: a move is judged by what it loses against the best move available at that moment, not by where the evaluation ends up, so a mistake is a mistake whether you are ahead or behind. Moves that lose up to about 0.3 pawns count as playable, moves losing more than about 1 pawn do not. Moves that lose more than roughly 1.5 to 3.5 pawns are obvious blunders: nobody seriously considers them, so they do not count as options at all. A node counts as much as it is a real decision: with one real option, or a forced move, there is nothing to decide and the node weighs 0 in the average, while a node with two or more real options weighs fully. So a sharp decision followed by a forced move by the same side scores 0.5 for that side. Players pick worse moves less often but never never: every considered move has some chance of being played, and the chance falls smoothly with the loss (a move losing 40 cp is played about 2.7 times less often than the best). Each node is weighted by how likely the game is to reach it. White and Black are averaged separately and then combined so the worse side dominates.

The balance of the root stays absolute: only the judgement of moves is relative.

### 4.3 `line_traps` (explorer default)

Code: `line_traps.py`. Node judgement exactly as in 4.2 (`d_v`, `s_v`, `p_c`), with band defaults 20/70 cp instead of 30/100.

```text
t_v      = d_v * s_v                                   trap at node v for its mover
surv_X(v) = (1 - t_v if X moves at v else 1) * sum over considered c of p_c * surv_X(c)
T_X      = 1 - surv_X(root)                            chance X meets a trap along the line
S_X      = 1 - (1 - T_X)^(2 / n_X)                     n_X = X's own decisions in the tree (R10)
S        = 1 - H(1 - S_W, 1 - S_B)                     H = harmonic mean
```

In plain words: follow the game down the tree the way players would choose moves, and ask how likely each side is to run into a spot where only one move keeps the balance. One such spot on a main line counts fully; it is not averaged away by all the harmless decisions around it. The result is scaled to two own decisions so the score does not grow just because the tree is deeper. A move counts as fully playable up to about 0.2 pawns worse than the best and as unplayable from about 0.7 pawns worse: at Super GM level, giving away more than half a pawn is a real mistake.

Why this replaced the average (2026-12-15): on real trees, `relative_lines` never went above 0.17 even for positions with a clear only move at White's first turn, because one trap was averaged with many harmless nodes and the 30/100 band counted 60-80 cp losses as half playable. See section 5.1.

## 5. Findings

### 5.1 Real data

Every analysis before 2026-12-15 was run without castling rights and has been removed from the findings (archived in `archive/no-castling/`).

**Sharpness study, 2026-12-15** (68 positions with full S2 trees from `s2-screen-1` and `s2-siblings-1`; scripts were temporary, numbers reproducible from the trees):

- Most decisions are easy. Gap between best and second-best move: median 6 cp, 90 % at most 27 cp, 1 % at least 83 cp. In 87 % of decision points all five moves are inside the 30/100 band.
- `relative_lines` stayed at median 0.01, max 0.17, for two reasons: averaging (one trap among about 30 harmless nodes per side counts a few percent) and the lenient band (alternatives losing 60-80 cp counted as half playable).
- References for the band. Lichess judges a move by the win chances it loses (same logistic as `score_loss`): inaccuracy 0.1, mistake 0.2, blunder 0.3 on the -1..1 scale, which near equality is about 55, 110 and 170 cp. Regan and Haworth (2011, "Intrinsic Chess Ratings") fit a move-choice model to 2700-rated players (s = 0.080, c = 0.513); it gives a 2700 player about 19 % chance of missing the only move in 826779 (alternatives 63-80 cp worse). Used alone as a score it fails R3 and R4 (it treats forced moves and 400 cp blunders as 4-16 % errors), so it is a calibration reference for the choice model, not a replacement.
- Engine noise measured at about 6-8 cp between reruns. A 15/55 band was too close to it (worst spread 0.25 per position at 8 cp noise); 20/70 holds rank stability 0.94 with worst spread 0.065.
- Effect of `line_traps` (20/70, along lines) on the explorer data at the time (85 trees): sharpness median 0.08, max 0.96. Of 42 positions with balance >= 0.7, one drops below playability 0.6:

| Position | Root | `relative_lines` | `line_traps` | Playability | What happens |
|---|---|---|---|---|---|
| 363798 | +14 | 0.03 | 0.61 | 0.95 -> 0.55 | only 1.g3 holds; every other first move gives Black +0.42 to +0.51 |
| 659764 | +17 | 0.16 | 0.41 | 0.86 -> 0.71 | Black must find ...b6 in the f3/f4 lines; alternatives lose 1.3-3.6 pawns |
| 826779 | +49 | 0.17 | 0.96 | about 0.05 either way | only 1.e4 keeps the edge; already excluded by balance |
| 518 (standard) | +23 | 0.00 | 0.02 | 0.88 -> 0.87 | several good moves everywhere |

- Most balanced positions are not sharp, and that is a finding, not a calibration problem: the score is not stretched to fill [0, 1].
- Not solved: 38 % of only-move spots (123 of 325) are captures or recaptures, which are usually easy to see. Without a model of how hard a move is to find (open question 1, HumanEval) this is reported, not scored.


Code-level observation that does not depend on data: the balance score is a ramp from 1.0 at 0 cp to 0.0 at the threshold (midpoint at threshold/2), not a plateau. +0.3 with threshold 50 already scores about 0.03. If the intent is "up to +-0.3 is fully balanced", the function does not implement that (open question 5).

### 5.2 Synthetic trees (`playable_lines`)

What works: all-wide 0.000, two playable per ply 0.375, three 0.167, forced 0.000, identical over d = 2..5. Signal: Spearman 0.87 on a gap population (regret 0.94, `count_v1` 0.86; the generator favours regret). Noise sigma = 20: rank stability 0.97.

What breaks:

1. **Cliff.** One good move + alternatives losing 199 cp -> 1.000, 200 cp -> 0.000. Exclude mode divides by (1 - t), and uniform trees cancel the taper.
2. **Blunders inflate the option count.** Two good + three -400 = 0.375, but one good + four -400 = 0.000: obviousness comes only from the best-vs-second gap, and the denominator `m` counts blunders.
3. **Absolute band.** Black at -50 playing to +50 loses 100 cp but `w` is about 0.9. White at +90 playing to +100 loses 10 cp but `w` is about 0. Absolute eval is roughly root minus White's losses plus Black's losses, so both sides' mistakes cancel. A shifted all-wide tree at +80 gets 0.63 sharpness.
4. **Nobody blunders.** Reach is zero for any move at or beyond 100 cp absolute.
5. **Early vs late.** Reach sums to 1 per ply, so there is no implicit extra early weight for full plies. A single early narrow node (0.267) still outweighs a single late one (0.006).
6. **Harmonic colour combine** is roughly the worst side.
7. **Noise band.** Alternatives at -80 with sigma = 20 give sd 0.11, range 0.15-0.80.
8. **No resolution among good positions.** All within 10 cp -> 0.00-0.04.

Other variants: `count_v1` rates forced as 1.0; `regret` rates -400 blunders sharpest.

### 5.3 Engine benchmark (2026-12-14)

Stockfish 19, config XS, 6 positions, 12 of 15 cores, light parallel desktop use (timings are indicative). Each mode was run twice. The positions lacked castling rights; that does not affect the speed comparison, but the eval agreement and noise numbers from this benchmark were removed and must be re-measured (R19).

| Mode | Run 1 | Run 2 |
|---|---|---|
| batch (12 single-thread engines) | 232 s | 225 s |
| single (1 engine, 12 threads) | 1162 s | 1809 s |

- Batch is 5-8x faster with the same agreement between repeats as single, and is the default mode.
- Pruning varies with engine noise: a node near the prune threshold (50 cp in XS) can fall on either side between runs. With `prune_threshold` 150 (S2, REF) this matters less.

## 6. Evaluation

Code: `criteria.py` (criteria R1 to R16, scorers), `synthetic.py` (tree builders, populations, noise, shifts), `scorecard.py`. Tests: `tests/test_sharpness_criteria.py`.

- A **scorer** is a variant with resolved default parameters and a cap. Sharpness in [0, 1] is `1 - forgiveness(raw, 0, cap, "linear")`. Default scorers: `count_v1` (cap 1), `regret` (cap 0.04, the viewer default), `playable_lines` (cap 1), `relative_lines` (cap 1), `line_traps` (cap 1).
- Each criterion computes one value and, for checks, a pass flag. Seeds are fixed inside the criteria, so results are deterministic. R14 is report-only.
- Populations: three random generators with a hidden difficulty (higher = sharper): `gap` (cumulative exponential gaps, hidden mean gap 3-60 cp), `count` (each alternative playable with hidden probability p, else a real mistake; difficulty 1 - p), `mixed` (like `gap`, plus forced nodes with probability 0.2 and occasional blunders of 300-500 cp).
- R1 checks the raw variant values, because the rescale clamps to [0, 1] by construction.
- Expected failures today (marked xfail in the tests, with reasons; the tests run every criterion on `playable_lines`, `relative_lines` and `line_traps`):
  - `playable_lines`: R6, R7, R11, R15, R16.
  - `relative_lines`: R13 (rank stability 0.94 against the 0.95 target; worst sd 0.18 is inside the 0.20 target).
  - `line_traps`: R7 (0.060 change per cp against 0.05: the stricter band moves faster), R12 (0.79 on `gap`, just below 0.8), R13 (0.84 at 20 cp noise; 0.94 at the measured 6-8 cp).
- Remove an id from `EXPECTED_FAILURES` once the variant fixes it; strict xfail forces this.
- R6 compares the edited node's own sharpness before and after the edit (a one-ply tree of that node and its replies, scored for the node's mover). The whole-tree rise share is printed in the detail as information.
- R12 grades `gap` and `count`; `mixed` is shown in the detail only.

Run:

```sh
uv run poe scorecard
uv run pytest tests/test_sharpness_criteria.py
```

### Scorecard snapshot

Generated 2026-12-15 with default parameters (regenerate with `uv run poe scorecard`). ✅ pass, ❌ fail, — report only or not applicable.

| ID | Criterion | Target | count_v1 | regret | playable_lines | relative_lines | line_traps |
|---|---|---|---|---|---|---|---|
| R1 | Scores in [0,1] | min >= 0 and max <= 1 | 0.000 ✅ | 0.000 ✅ | 0.000 ✅ | 0.000 ✅ | 0.000 ✅ |
| R2 | All playable is not sharp | max total <= 0.05 | 0.001 ✅ | 0.288 ❌ | 0.000 ✅ | 0.000 ✅ | 0.000 ✅ |
| R3 | One real line is sharp | min total >= 0.95 | 0.622 ❌ | 1.000 ✅ | 1.000 ✅ | 1.000 ✅ | 1.000 ✅ |
| R4 | Trivial lines are not sharp | max total <= 0.05 | 1.000 ❌ | 1.000 ❌ | 0.000 ✅ | 0.000 ✅ | 0.000 ✅ |
| R5 | Second option matters most | non-increasing and (s1-s2)/(s4-s5) >= 3 | 0.117 ❌ | 0.000 ❌ | 10.000 ✅ | 10.000 ✅ | 3.226 ✅ |
| R6 | More playable is never sharper | share of edited nodes whose own sharpness rises = 0 | 0.121 ❌ | 0.000 ✅ | 0.195 ❌ | 0.000 ✅ | 0.000 ✅ |
| R7 | Smooth | max change per 1 cp <= 0.05 | 0.557 ❌ | 0.023 ✅ | 1.000 ❌ | 0.050 ✅ | 0.060 ❌ |
| R8 | Per-node judgement | strictly increasing in narrow node count | 0.000 ❌ | 0.000 ❌ | 0.004 ✅ | 0.047 ✅ | 0.024 ✅ |
| R9 | Early narrowness weighs more | white(early) > white(late) | 0.738 ✅ | 0.619 ✅ | 0.261 ✅ | 0.141 ✅ | 0.936 ✅ |
| R10 | Depth independence | max spread over depth <= 0.02 | 0.197 ❌ | 0.000 ✅ | 0.000 ✅ | 0.000 ✅ | 0.000 ✅ |
| R11 | Colour symmetry | max difference <= 0.02 | 0.274 ❌ | 0.002 ✅ | 0.138 ❌ | 0.002 ✅ | 0.000 ✅ |
| R12 | Signal | min Spearman over gap and count >= 0.8 (mixed report only) | 0.827 ✅ | 0.717 ❌ | 0.867 ✅ | 0.871 ✅ | 0.793 ❌ |
| R13 | Noise robustness | rank stability >= 0.95 and worst sd <= 0.20 | 0.986 ✅ | 0.723 ❌ | 0.960 ✅ | 0.937 ❌ | 0.842 ❌ |
| R14 | Resolution among good positions | share with total <= 0.02 (lower is better), IQR in detail | 0.050 — | 0.000 — | 0.115 — | 0.105 — | 0.050 — |
| R15 | Relative judgement | max spread over offsets <= 0.02 | 0.465 ❌ | 0.002 ✅ | 0.344 ❌ | 0.008 ✅ | 0.009 ✅ |
| R16 | Nobody is perfect | no unreachable moves, no out-of-order nodes | nan — | 0.000 ✅ | 0.195 ❌ | 0.000 ✅ | 0.000 ✅ |

Reading it:

- `line_traps` passes every structural check including R9 by a wide margin (0.94: an early only move dominates). It fails R7, R12 and R13 narrowly, all because a stricter band reacts more strongly to small eval changes; at the measured engine noise it keeps rank 0.94.
- `relative_lines` passes every check except R13: rank stability under 20 cp noise is 0.94 (target 0.95), worst-scenario sd 0.18. The noisy case is alternatives losing about 80 cp, where the 30 -> 100 cp playable ramp is steepest. R7 passes exactly at the target (0.050).
- `playable_lines` fails R6, R7, R11, R15 and R16. R6/R7 are the cliff and blunder flaws; R11, R15 and R16 come from the absolute band and the reach model (section 5.2).
- R11: the colour asymmetry only appears when alternatives lose about 70 cp, so that reach flows into slightly worse lines whose evals have drifted. With alternatives at 150 or 400 cp the mirror is exact. `regret`, which is relative, passes.
- R12 grades `gap` (0.87) and `count` (0.94); `mixed` (0.74 for `relative_lines`, 0.73 for `playable_lines`) is report only, because forced nodes and huge blunders lower sharpness by design (R4).
- `regret` passes most structural checks but fails the principles that need an absolute notion of "playable" (R2, R4, R5) and is less stable under noise.

## 7. Choosing k and d

Plain words: planning a medical study starts with the question of how many patients are needed to see an effect with confidence. Too few and the result is noise; too many and money is wasted. Here the "patients" are analysed positions and the "dose" is the size of the tree: how many moves per ply (`k`) and how many plies (`d`) we ask the engine for. A huge tree is the gold standard but takes thousands of engine calls per position. We run a few positions once with a very large tree, then check how much smaller trees agree with it, and pick the cheapest one that agrees well enough.

Design:

- Reference sample of 50-100 positions spread across balance, including (518, 518).
- One reference run with config `REF` in `analysis_configs.toml` (k = 8, d = 6, Stockfish depth [30, 20, 20, 20, 20, 20], balanced threshold 150, so the analyzer prunes less).
- Truncate offline to every k in 2..8 and d in 2..6 (`truncate` in `tree.py`: top-k children per node by the mover's eval, nodes deeper than d dropped).
- Metrics per (k, d) against the untruncated reference scores: Spearman correlation with a bootstrap 95% CI over positions; pass/fail agreement at a cutoff (sharpness <= cutoff = pass); mean engine calls (one multipv call per node with children).
- Pick the cheapest config meeting the targets, e.g. Spearman >= 0.9 and agreement >= 95%.
- Check that the reference itself has converged by comparing it with one step smaller (for example k = 7 or d = 5).
- Two-stage pipeline: a cheap config filters all 921,600 positions; a larger one ranks the survivors.
- Prefer even d: with odd d White gets one more decision than Black.
- Unpruned engine calls: k5d3 31, k5d4 156, k8d4 585, k8d5 4,681, k8d6 37,449.

Run:

```sh
uv run poe kd-study --analysis-dir analysis
uv run poe kd-study --synthetic 20 --seed 1
```

The synthetic mode builds k = 8, d = 6 reference trees from the `gap` generator, which is large (hundreds of thousands of nodes per tree); N = 30 takes about 2 minutes. The study widens the scorer's `k` to 8, so truncation alone decides how many moves count.

First synthetic run (N = 30, seed 1, `playable_lines`, cutoff 0.3), selected rows:

| k | d | calls | Spearman | 95% CI | agreement |
|---|---|---|---|---|---|
| 5 | 2 | 6 | 0.90 | [0.77, 0.97] | 0.73 |
| 5 | 3 | 31 | 0.97 | [0.90, 0.99] | 0.80 |
| 4 | 4 | 85 | 0.97 | [0.91, 1.00] | 0.77 |
| 5 | 4 | 156 | 0.97 | [0.90, 0.99] | 0.83 |
| 8 | 4 | 585 | 0.99 | [0.94, 1.00] | 0.90 |
| 8 | 5 | 4,681 | 1.00 | [0.98, 1.00] | 1.00 |

This only tests the machinery. Synthetic trees have the same statistics at every ply, so depth adds little; real trees can narrow late. Ranking converges fast, pass/fail agreement converges slowly, and with 30 positions the confidence intervals are wide.

Caveats:

- **multipv subset**: the top 5 inside a multipv-8 search can differ from a multipv-5 search (the engine's lines compete for effort differently), so truncation only approximates a smaller run.
- Stockfish depth per ply is a third knob and is not varied here (R19).
- Nothing sees beyond the reference depth.
- Maia (a human move prediction model trained on standard chess; transfer to DFRC unknown) is a possible future source for reach and for "hard to find".

### 7.1 Outlier hunting and sampling plan

Plain words: most positions are expected to score near 0, because most balanced positions offer several fine moves. The score's job is to catch the rare narrow positions. So the main study metric is **recall of flagged positions**: the share of positions the large reference tree flags (sharpness >= `--flag-at`, default 0.2) that a cheap config also flags. A missed outlier enters a tournament pool; a false alarm only costs a re-analysis. Precision (share of config-flagged positions the reference also flags) is secondary. `kd-study` reports both, plus the flagged counts, next to Spearman and agreement.

Two-stage screening:

1. Cheap config with a generous flag threshold on all balanced candidates.
2. Large config only on the flagged positions.

Statistics:

- With n random positions and zero outliers found, the 95% upper bound on the outlier rate is about 3/n: 300 positions -> about 1%.
- A 1% outlier rate is seen at least once in 34 positions with probability only about 29% (1 - 0.99^34), in 300 with about 95%.

Plan:

| Sample | Config | Purpose |
|---|---|---|
| Reference point 518/518 | `REF` (k = 8, d = 6) | Convergence check of the reference |
| About 300 random balanced positions | k = 5, d = 4 (about 156 calls each) | Volatility statement and outlier rate |
| About 20 positions (top flagged of the 300 plus random) | `REF` | Validate the screen (recall, precision) |

## 8. Decisions log and open questions

Decisions (project owner):

- 2026-12-15: **`line_traps` is the explorer's sharpness** (band 20/70 cp, traps counted along lines, normalised to two own decisions). Do not stretch the score to the data: if few positions are sharp, that is the finding. `relative_lines` stays for comparison.
- The playable band must **taper smoothly**, not cut off binary.
- 2026-12-14: **relative loss replaces the absolute band** for judging moves (`relative_lines`): a move is judged by the win probability it loses against the best sibling (R15). Balance stays absolute at the root.
- 2026-12-15: **balance = 1 − (root eval / 50 cp)², 0 beyond 50 cp** (scoring only, set in `web/export.py`): flat near 0.00, 0.75 at ±0.25 (a real edge at top level), 0 at ±0.50; the standard position (+0.23) scores 0.79. Mate counts as 0. Exploration is separate: root ±50 and prune 150 stay in the analysis configs. Scoring parameters can be changed and re-exported without new engine runs.
- 2026-12-15: **all results before this date are invalid** (no castling rights in the starting FEN). Findings based on them were removed, the data archived in `archive/no-castling/`.
- 2026-12-14: **obvious-blunder ramp 150 -> 350 cp** (was 100 -> 200). The old values left no room for real-but-bad moves and caused the cliff (section 5.2, item 1).
- 2026-12-14: **forced and obvious nodes count as decision weight 0** in the average (no exclusion), so a sharp decision followed by a forced move by the same side scores 0.5 for that side.
- 2026-12-14: **reach is a softmax over loss with tau 40 cp**, so every considered move can be played and worse moves are played less often (R16).
- A line becomes **trivial** whenever a move is forced or extremely obvious, at any ply. That does not make the earlier steps trivial if they had real alternatives: triviality is judged per node.
- Starting values (superseded for `line_traps` by 20/70 on 2026-12-15): playable up to about 0.3 pawns, a huge blunder about 1 pawn. These are placeholders. Once data exists, constants are cheap to recalculate and adjust.
- **Early vs late**: decided as implicit (no explicit weight); reach does give a single early narrow node more weight than a late one (R9).
- **Root offset**: a known small effect, handled by the harmonic mean of balance and forgiveness; at most about 0.06 playability between a root at 0 and +20.

Under review:

- **Analyzer pruning**: the analyzer prunes on absolute `|eval| >= prune_threshold` (`root_threshold` for the root), which interacts with relative scoring (a line that is relatively fine but absolutely lost is cut off before scoring).

Open questions:

1. **Trivial detection**: whether the cp-gap heuristic and forced moves are enough to detect "extremely obvious" moves such as recaptures with several legal moves.
2. **Band and huge-blunder constants**: band 20/70 cp for `line_traps` (30/100 in `relative_lines`), obvious blunders 150/350 cp. Next calibration source: fit the choice temperature to Regan's 2700 model or to Maia. Tune once data and the viewer show the effect; also consider showing the win-probability equivalent.
3. ~~Aggregation~~: decided 2026-12-15 for the explorer: chance of a trap along the line (`line_traps`). Colour combine stays harmonic.
4. **Draw probability**: win probability alone is currently used; Stockfish's own WDL adds no information beyond eval and ply, so a draw dimension would need another source.
5. ~~Balance plateau~~: decided 2026-12-15, see the decisions log.
6. **Depth stability**: does 3-ply sharpness rank positions like 4-ply? Section 7 answers this with data once the REF run exists (Stockfish is not installed in the development environment).
7. **Ground truth**: no objective label exists. Option: rate 10-15 positions by hand in the viewer and check which variant ranks them best.
8. **Resolution (R14)**: whether a wider or deeper tree or an extra measure is needed to rank positions that all pass.

## 9. Reference scenarios

Should hold for any final definition:

- All 5 top moves at every ply stay inside the band -> sharpness near 0.
- One playable line and four losing alternatives at every ply -> 1.0.
- Same, but the line is forced from move 1 (one legal move, or everything else drops a piece) -> not sharp.
- Two playable lines at one ply -> clear drop from the one-line value; 50 versus 51 playable lines -> almost the same value.
- One wide node among four narrow nodes sits between the all-narrow and all-wide cases.
- Rankings must not depend on k or d beyond the censoring described in section 1.1.

## 10. Validation studies (2026-12-16)

All S2 results come from root search depth 30, multipv 5, Stockfish 19; measured noise so far is about 4 cp median between runs and 6-8 cp between mirrored pairs. Two studies check what that depth and eval can support. Code: `src/dfrc_analysis/studies/`.

Questions:

1. **Is depth 30 enough?** Root eval at depths 20/25/30/35/40 against the deepest available depth: error, best-move agreement, and how often the balance verdict (|cp| <= 25, <= 50) flips.
2. **Noise.** A second search at depth 30 from a fresh hash gives the repeat noise of the search itself.
3. **Does the root eval predict self-play score?** White score per id against S2 root cp.
4. **Does sharpness predict decisive games at weak play?** Decisive rate against max(sw, sb) at 2,000 nodes per move, versus 100,000 nodes per move.
5. **Draw rates** per id and strength.

Study files (`name`, `note`, `ids`): `studies/depth-1.toml` (50 ids stratified by S2 |root eval|) and `studies/selfplay-1.toml` (30 ids, 100 games per id and strength, Stockfish against itself, fixed nodes per move, 6 random opening plies within 25 cp of the best move, resign/draw adjudication).

Commands (single-thread engines, `--workers` defaults to all cores but two; both resume and finish by writing the report):

```sh
uv run python -m dfrc_analysis.studies depth depth-1
uv run python -m dfrc_analysis.studies depth depth-1 --d40 all
uv run python -m dfrc_analysis.studies selfplay selfplay-1
uv run python -m dfrc_analysis.studies report <study>
```

The depth study runs all cheap searches first, then depth 40 (multipv 1) for the ids with |S2 root cp| 18-58 only (`--d40 subset`, the default); `--d40 all` adds the missing ids. The report works with partial depth-40 coverage.

Results go to `studies/results/`: `<study>.jsonl` (append-only raw, resumable), `<study>.parquet` (zstd 19) and `<study>.md` (report with a rule-based Conclusion section).

### 10.1 Depth study results (depth-1, 2026-12-16)

279 searches on 50 ids, single-thread engines (5 searches at 1 GB hash, the rest at 512 MB; hash size changes results less than the noise below). Depth 40 (multipv 1) ran for the 29 ids near the cutoffs. Raw data and the generated report: `studies/results/depth-1.{jsonl,parquet,md}`.

| Comparison (best-move cp, White POV) | median abs diff | p90 | max | mean signed shift | flips at ±25 | flips at ±50 |
| --- | --- | --- | --- | --- | --- | --- |
| depth 20 → 35 (n = 50) | 9 | 19 | 33 | +0.6 | 4 | 7 |
| depth 25 → 35 (n = 50) | 6.5 | 15 | 22 | +1.0 | 5 | 5 |
| depth 30 → 35 (n = 50) | 5 | 11 | 19 | +1.9 | 5 | 4 |
| depth 30 → 40 (n = 29, cutoff band) | 8 | 13 | 27 | +3.4 | 6 | 4 |
| depth 35 → 40 (n = 29, cutoff band) | 6 | 11 | 19 | +0.4 | 9 | 2 |
| S2 run (12 threads) vs study depth 30 (n = 50) | 4 | 11 | 20 | – | – | – |

Findings:

1. **The eval does not converge between depth 30 and 40.** Depth 35 → 40 moves about as much as 30 → 35. A root eval at this level is uncertain by about ±10 cp at any depth tested; deeper search buys a different estimate, not a more certain one.
2. **No systematic bias.** Deeper searches do not push positions towards or away from 0.00 (mean shift +0.4 to +3.4 cp); depth 30 is neither optimistic nor pessimistic.
3. **Hard cutoffs near ±25 are coin flips for positions within about 10 cp of them.** In the cutoff band, 6 of 29 verdicts change between depth 30 and 40, and 9 between 35 and 40 (examples: 160 +24 → +30, 828673 +12 → +32). This supports the smooth balance curve over a hard cut.
4. **A different best move is not an error.** Depth 30 and 35 disagree on the best move for 20 of 50 ids, but for 48 of 50 the depth-35 choice is within 10 cp of the best in depth 30's top 5: near-equal moves swapping places.
5. **Single-thread repeats are exact** (50 of 50 identical). The run-to-run noise in production comes from the 12-thread search (median 4 cp, max 20), about the same size as the depth effect.
6. **Cost per position on one core:** depth 20 32 s, 25 2.6 min, 30 9.4 min, 35 25 min (2.6× depth 30); depth 40 at multipv 1 14 min.

Decisions:

- **Keep depth 30** for the screen and the trees; going deeper costs 2.6× or more without reducing uncertainty.
- **Treat a root eval as ±10 cp.** A pool picker marks positions within 10 cp of a cutoff as borderline rather than in or out.
- **Re-check final tournament pools** (a few hundred positions) with a deeper search or a second engine before use; not needed for the full screen.
