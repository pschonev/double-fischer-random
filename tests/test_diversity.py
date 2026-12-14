import random
from collections.abc import Sequence

import numpy as np

from dfrc_analysis.positions.diversity import (
    position_distance,
    select_diverse,
    select_diverse_siblings,
    setup_distances,
)
from dfrc_analysis.positions.positions import (
    N_FRC,
    chess960_to_dfrc_uid,
    dfrc_to_chess960_uids,
    get_chess960_position,
)
from dfrc_analysis.positions.siblings import sibling_group_of
from dfrc_analysis.positions.similarity import sorensen_dice_hamming

TOTAL = N_FRC * N_FRC


def min_pairwise(ids: Sequence[int]) -> float:
    table = setup_distances()
    white, black = (
        np.array(v) for v in zip(*map(dfrc_to_chess960_uids, ids), strict=False)
    )
    both = (
        table[white[:, None], white[None, :]] + table[black[:, None], black[None, :]]
    ) / 2
    np.fill_diagonal(both, np.inf)
    return float(both.min())


def test_setup_distances_match_the_similarity_measure() -> None:
    table = setup_distances()
    assert table.shape == (N_FRC, N_FRC)
    assert np.allclose(table, table.T)
    assert (np.diag(table) == 0).all()
    for i, j in [(0, 1), (518, 0), (959, 17), (100, 800)]:
        expected = sorensen_dice_hamming(
            get_chess960_position(i),
            get_chess960_position(j),
        )
        assert table[i, j] == expected


def test_position_distance_is_the_mean_of_both_setup_distances() -> None:
    table = setup_distances()
    a, b = chess960_to_dfrc_uid(518, 3), chess960_to_dfrc_uid(100, 3)
    assert position_distance(a, b) == table[518, 100] / 2
    assert position_distance(a, a) == 0


def test_selection_is_deterministic_and_avoids_existing() -> None:
    pool = random.Random(0).sample(range(TOTAL), 2000)
    existing = pool[:100]
    first = select_diverse(50, pool, existing, random.Random(5))
    assert first == select_diverse(50, pool, existing, random.Random(5))
    assert first != select_diverse(50, pool, existing, random.Random(6))
    assert len(set(first)) == 50
    assert set(first) <= set(pool)
    assert not set(first) & set(existing)


def test_diverse_picks_are_farther_apart_than_a_random_sample() -> None:
    pool = random.Random(1).sample(range(TOTAL), 5000)
    diverse = select_diverse(300, pool, [], random.Random(2))
    sampled = random.Random(2).sample(pool, 300)
    assert min_pairwise(diverse) > min_pairwise(sampled)


def test_coverage_comes_first() -> None:
    rng = random.Random(3)
    pool = [chess960_to_dfrc_uid(w, (w * 7 + 3) % N_FRC) for w in range(N_FRC)]
    pool += rng.sample(range(TOTAL), 1000)
    picks = select_diverse(N_FRC, pool, [], rng)
    assert len({dfrc_to_chess960_uids(i)[0] for i in picks}) == N_FRC


def test_sibling_selection_takes_whole_free_groups() -> None:
    group_ids = sorted(
        {
            sibling_group_of(i).group_id
            for i in random.Random(4).sample(range(TOTAL), 600)
        }
    )
    blocked = sibling_group_of(group_ids[0]).members[-1]
    picks = select_diverse_siblings(40, group_ids, [blocked], random.Random(7))
    assert picks == select_diverse_siblings(40, group_ids, [blocked], random.Random(7))
    assert len(set(picks)) == 40
    assert group_ids[0] not in picks
    assert all(sibling_group_of(p).group_id == p for p in picks)
