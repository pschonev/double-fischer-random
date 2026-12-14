# Positions, sibling groups and sampling

## Glossary

The single source of truth for the terms used in code, docs and the CLI.

### Basics

- **Setup**: the order of the eight back-rank pieces for one colour. There are 960 (the Chess960 setups), numbered 0..959.
- **Position**: a pair (White's setup, Black's setup). There are 960 x 960 = 921,600.
- **DFRC id**: one number per position, 0..921,599. The standard chess position is 518. See [Id convention](#id-convention).

### Symmetry types

A property of one position. Every position has exactly one type.

| Type | Meaning | Example id | Count |
| --- | --- | --- | --- |
| mirrored | White and Black have the same setup | 518 | 960 |
| flipped | Black's setup is White's read in reverse order; the position looks identical after turning the board by 180 degrees | 498255 | 960 |
| asymmetric | everything else | | 919,680 |

"Flipped" follows the "flip board" button of chess apps (strictly, that is a 180 degree rotation).

### Operations

An operation moves from one position to another. There are three basic ones:

| Code | Name | What changes |
| --- | --- | --- |
| `S--` | swap | White and Black exchange setups |
| `-W-` | reverse White | White's setup is read in reverse order |
| `--B` | reverse Black | Black's setup is read in reverse order |

Two combinations have names:

| Code | Name | What changes |
| --- | --- | --- |
| `-WB` | reverse both | both setups are reversed |
| `SWB` | flip | swap plus reverse both: the position as seen from the other side of the board |

`SW-` and `S-B` have no names. A mirrored position is unchanged by swap; a flipped position is unchanged by flip.

An **operation code** is the three-letter string (positions S, W, B; `-` for an operation not applied) that tells which operations lead from a position to another one. The code of a position is measured from its group id member (see below): `---` (itself), `--B`, `-W-`, `-WB`, `S--`, `S-B`, `SW-`, `SWB`.

### Sibling groups

- **Siblings**: all positions that can be reached from each other through these operations, 4 or 8 including the position itself. There is no hierarchy among them.
- **Sibling group**: the whole set of siblings.
- **Group id**: the smallest id in the sibling group. Only a label.
- **Small groups** have 4 members (2 mirrored and 2 flipped); there are 480. **Large groups** have 8 members, all asymmetric; there are 114,960.
- **Sibling conjecture**: every bad position has a good sibling (see [roadmap](roadmap.md), 2.2).

### Similarity

- **Setup distance**: how different two setups are, from 0 (identical) to 1 (`sorensen_dice_hamming`).
- **Position distance**: the mean of the White-setup distance and the Black-setup distance.
- **Novelty**: the distance of a position to the closest position already in a set. Diverse selection maximises it.
- **Coverage**: how evenly the setups are used in a set, per colour.
- **Diversity**: how spread out a set is (coverage plus the distance of the closest pair).
- **Play similarity**: similarity in actual play (trees, structures under best play). Different from all setup-based measures above; not implemented, see [roadmap](roadmap.md).

### Quality of a position

Defined in [sharpness.md](sharpness.md): **balanced** (the engine sees no clear advantage), **playable**, **sharp** and **outlier**.

## Id convention

A DFRC position is a pair (White's setup, Black's setup), each a Chess960 index 0..959. Its id is

```text
dfrc_id = chess960_to_dfrc_uid(white_id, black_id)
```

- The 960 mirrored positions (`white == black`) take the ids 0..959, so id = index. The standard position is 518.
- All other pairs take 960..921,599, row by row. All 921,600 ids are distinct positions.
- Result files are named `<dfrc_id>.json`; the id is always derived from the params, never from an old file name.

Migration (2026-12-14): the 73 legacy XS files were named with the swapped pair (Black's index first). They were moved to `analysis/legacy-xs/` and renamed by `chess960_to_dfrc_uid(white_id, black_id)` of their params, so that a file name can no longer disagree with its content.

## Type conditions

`rev(i)` is the setup of index `i` read right to left (an involution without fixed points).

| Type | Condition | Count |
| --- | --- | --- |
| mirrored | `black == white` | 960 |
| flipped | `black == rev(white)` | 960 |
| asymmetric | everything else | 919,680 |

## How sibling groups are built

The operations applied to a position (W, B), in the order S, W, B: first the swap, then each colour's setup is reversed if its letter is set.

| Code | White | Black |
| --- | --- | --- |
| `---` | W | B |
| `--B` | W | B' |
| `-W-` | W' | B |
| `-WB` | W' | B' |
| `S--` | B | W |
| `S-B` | B | W' |
| `SW-` | B' | W |
| `SWB` | B' | W' |

(`'` means reversed.)

Why at most 8: each operation (swap, reverse White, reverse Black) only toggles one of three binary switches, and the operations commute, so the reachable set has at most 2^3 = 8 members. For asymmetric positions all 8 are different. For mirrored and flipped positions, codes coincide pairwise and the sibling group has 4 members: 2 mirrored and 2 flipped (the type is not constant within a group).

Counts: 114,960 groups x 8 + 480 groups x 4 = 921,600. Every position belongs to exactly one sibling group. The group id is the smallest id in the group; a position's operation code is the first matching code (in the table order) relative to the group id member.

Example, the sibling group of the standard position:

| Code | White | Black | Id | Type |
| --- | --- | --- | --- | --- |
| `---` | RNBQKBNR | rnbqkbnr | 518 | mirrored |
| `--B` | RNBQKBNR | rnbkqbnr | 498255 | flipped |
| `-W-` | RNBKQBNR | rnbqkbnr | 513584 | flipped |
| `-WB` | RNBKQBNR | rnbkqbnr | 534 | mirrored |

The siblings are not duplicates: castling squares are fixed (king to g1/c1, rook to f1/d1), so reversing a setup changes how castling works. Sibling groups are computed from the id (`positions/siblings.py`), not stored. The sibling conjecture that builds on them is in [roadmap 2.2](roadmap.md).

## Setup distance in detail

`positions/similarity.py` `sorensen_dice_hamming` measures the setup distance of two 8-square setups, on a scale from 0 (identical) to 1:

- Hamming part: the share of squares that hold a different piece.
- Sorensen-Dice part: one minus the overlap of neighbouring piece pairs, including the edges ("start next to R", "R next to end"), so a setup that is merely shifted counts as similar.
- The result is the mean of the two parts.

Measured over all setups: symmetric as a matrix, zero on the diagonal, no triangle violations in 20,000 random triples, 50 distinct values, median 0.76 for random setups; the nearest neighbours of RNBQKBNR are at 0.24 to 0.29.

The position distance is the mean of the white-setup distance and the black-setup distance (`positions/diversity.py`, `position_distance`).

## Sampling

`poe run-create` draws positions that are neither analysed nor in another manifest.

| Option | Meaning |
| --- | --- |
| `--strategy diverse\|random` | default `diverse` |
| `--mix 25,25,50` | percent mirrored, flipped, asymmetric (sum 100) |
| `--siblings` | `--sample` counts whole sibling groups |
| `--candidates N` | size of the random asymmetric candidate pool for `diverse` (default 20000) |

- **random**: uniform sample per type.
- **diverse**: greedy farthest-point selection. The score of a candidate is, in order: how often its white setup was already used as White and its black setup as Black (coverage first), then the distance to the nearest position already chosen or already known (analysed or in a manifest), then a random tiebreak. The types are drawn in turn, weighted by remaining quota, from one shared set, so they also stay apart from each other. Mirrored and flipped have only 960 positions each, so all free ones are candidates; asymmetric candidates are a random pool.
- **Quotas**: mirrored and flipped shares are rounded, asymmetric takes the rest.
- **Siblings**: the mirrored and flipped shares merge into small groups (4 members), asymmetric is large groups (8 members). A group is eligible only if none of its members is excluded. Members are appended group by group in code order. For the distance, a group is represented by its group id member (a simplification); coverage counts all members. With `--include-standard` the standard position's group leads.

Diverse sampling over-represents unusual setups, so it biases outlier-rate estimates. Use `--strategy random` (or reweight by the sampling probabilities) for statements about the whole population.
