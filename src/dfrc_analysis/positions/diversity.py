import functools
import random
from collections.abc import Iterable, Sequence
from typing import Final

import numpy as np

from dfrc_analysis.positions.positions import (
    N_FRC,
    dfrc_to_chess960_uids,
    get_chess960_position,
)
from dfrc_analysis.positions.siblings import sibling_group_of
from dfrc_analysis.positions.similarity import sorensen_dice_hamming

type Candidate = tuple[int, ...]  # member ids; the first one represents the candidate

UNREACHED: Final[float] = 2.0  # above every real distance, which lies in [0, 1]
PENALTY_STEP: Final[float] = 4.0  # one coverage count outweighs any distance gain
WHITE_WEIGHT: Final[float] = 1e4  # white setups are covered before black ones
TIE_SCALE: Final[float] = 1e-6
OTHERS_CHUNK: Final[int] = 128


@functools.cache
def setup_distances() -> np.ndarray:
    """960x960 matrix of `sorensen_dice_hamming` between all Chess960 setups."""
    setups = [get_chess960_position(i) for i in range(N_FRC)]
    matrix = np.zeros((N_FRC, N_FRC))
    for i in range(N_FRC):
        for j in range(i + 1, N_FRC):
            matrix[i, j] = matrix[j, i] = sorensen_dice_hamming(setups[i], setups[j])
    matrix.flags.writeable = False
    return matrix


def position_distance(a_id: int, b_id: int) -> float:
    """Mean of the white-setup and black-setup distances of two positions."""
    table = setup_distances()
    a_white, a_black = dfrc_to_chess960_uids(a_id)
    b_white, b_black = dfrc_to_chess960_uids(b_id)
    return float((table[a_white, b_white] + table[a_black, b_black]) / 2)


def _decode(ids: Iterable[int]) -> tuple[np.ndarray, np.ndarray]:
    pairs = [dfrc_to_chess960_uids(i) for i in ids]
    return (
        np.array([w for w, _ in pairs], dtype=np.intp),
        np.array([b for _, b in pairs], dtype=np.intp),
    )


def _min_distance(
    white: np.ndarray,
    black: np.ndarray,
    other_white: np.ndarray,
    other_black: np.ndarray,
) -> np.ndarray:
    """Per row, the smallest position distance to any of the other positions."""
    table = setup_distances()
    nearest = np.full(len(white), UNREACHED)
    for start in range(0, len(other_white), OTHERS_CHUNK):
        ow = other_white[start : start + OTHERS_CHUNK]
        ob = other_black[start : start + OTHERS_CHUNK]
        both = table[white[:, None], ow[None, :]] + table[black[:, None], ob[None, :]]
        nearest = np.minimum(nearest, both.min(axis=1) / 2)
    return nearest


def _select(
    quotas: Sequence[int],
    pools: Sequence[Sequence[Candidate]],
    existing: Iterable[int],
    rng: random.Random,
) -> list[Candidate]:
    """Greedy picks by (setup reuse, -distance to nearest chosen/existing position, random).

    Reuse counts earlier uses of the candidate's white setup as White (weighted
    first) and black setup as Black. The next pick comes from the pool with the
    most picks still to make, so pools interleave in proportion to their quotas.
    """
    existing_ids = set(existing)
    clean = [
        [c for c in dict.fromkeys(pool) if existing_ids.isdisjoint(c)] for pool in pools
    ]
    for quota, pool in zip(quotas, clean, strict=True):
        if quota > len(pool):
            raise ValueError(f"asked for {quota} picks from {len(pool)} candidates")
    candidates = [c for pool in clean for c in pool]
    group = np.repeat(np.arange(len(clean)), [len(pool) for pool in clean])
    slots = max(map(len, candidates), default=1)
    white = np.zeros((len(candidates), slots), dtype=np.intp)
    black = np.zeros((len(candidates), slots), dtype=np.intp)
    valid = np.zeros((len(candidates), slots))
    for row, members in enumerate(candidates):
        white[row, : len(members)], black[row, : len(members)] = _decode(members)
        valid[row, : len(members)] = 1.0

    ex_white, ex_black = _decode(existing_ids)
    white_uses = np.bincount(ex_white, minlength=N_FRC)
    black_uses = np.bincount(ex_black, minlength=N_FRC)
    nearest = _min_distance(white[:, 0], black[:, 0], ex_white, ex_black)
    tiebreak = np.array([rng.random() for _ in candidates]) * TIE_SCALE

    remaining = list(quotas)
    taken = np.zeros(len(candidates), dtype=bool)
    chosen: list[Candidate] = []
    while any(remaining):
        target = max(range(len(remaining)), key=remaining.__getitem__)
        reuse = (white_uses[white] * WHITE_WEIGHT + black_uses[black]) * valid
        score = reuse.sum(axis=1) * PENALTY_STEP - nearest + tiebreak
        score[taken | (group != target)] = np.inf
        pick = int(np.argmin(score))
        taken[pick] = True
        remaining[target] -= 1
        chosen.append(candidates[pick])
        picked_white, picked_black = _decode(candidates[pick])
        np.add.at(white_uses, picked_white, 1)
        np.add.at(black_uses, picked_black, 1)
        nearest = np.minimum(
            nearest,
            _min_distance(white[:, 0], black[:, 0], picked_white, picked_black),
        )
    return chosen


def select_diverse_groups(
    quotas: Sequence[int],
    pools: Sequence[Sequence[int]],
    existing: Iterable[int],
    rng: random.Random,
) -> list[int]:
    """Diverse ids from several pools at once; picks interleave by remaining quota."""
    singles = [[(i,) for i in pool] for pool in pools]
    return [c[0] for c in _select(quotas, singles, existing, rng)]


def select_diverse(
    count: int,
    candidates: Sequence[int],
    existing: Iterable[int],
    rng: random.Random,
) -> list[int]:
    """`count` ids from `candidates`, far from each other and from `existing`."""
    return select_diverse_groups([count], [candidates], existing, rng)


def select_diverse_sibling_groups(
    quotas: Sequence[int],
    pools: Sequence[Sequence[int]],
    existing: Iterable[int],
    rng: random.Random,
) -> list[int]:
    """Diverse sibling groups (group ids in and out) from several pools at once.

    Simplification: a candidate group is placed by its group id member only, whose
    distance is taken to every chosen or existing position; setup coverage
    counts use all members. Groups with a member in `existing` are skipped.
    """
    groups = [[sibling_group_of(i).members for i in pool] for pool in pools]
    return [c[0] for c in _select(quotas, groups, existing, rng)]


def select_diverse_siblings(
    count: int,
    candidate_group_ids: Sequence[int],
    existing_ids: Iterable[int],
    rng: random.Random,
) -> list[int]:
    """`count` diverse sibling group ids; see `select_diverse_sibling_groups`."""
    return select_diverse_sibling_groups(
        [count],
        [candidate_group_ids],
        existing_ids,
        rng,
    )
