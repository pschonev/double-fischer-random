import random

import numpy as np

from dfrc_analysis.positions.positions import (
    N_FRC,
    chess960_to_dfrc_uid,
    dfrc_to_chess960_uids,
    get_chess960_position,
)
from dfrc_analysis.positions.siblings import (
    OPERATION_CODES,
    apply_operation,
    count_symmetry_types,
    group_id,
    members_in_code_order,
    operation_code,
    reversed_setup,
    sibling_group_of,
    symmetry_type,
)

TOTAL = N_FRC * N_FRC
LARGE_GROUPS = 114_960
SMALL_GROUPS = 480


def all_member_ids() -> np.ndarray:
    """Per id, the ids of its 8 coded siblings (vectorised version of sibling_group_of)."""
    rev = np.array([reversed_setup(i) for i in range(N_FRC)])
    ids = np.arange(TOTAL)
    offset = np.maximum(ids - N_FRC, 0)
    row, remainder = np.divmod(offset, N_FRC - 1)
    diagonal = ids < N_FRC
    white = np.where(diagonal, ids, row)
    black = np.where(diagonal, ids, np.where(remainder < row, remainder, remainder + 1))

    def uid(w: np.ndarray, b: np.ndarray) -> np.ndarray:
        return np.where(w == b, w, N_FRC + w * (N_FRC - 1) + np.where(b < w, b, b - 1))

    columns = []
    for code in OPERATION_CODES:
        first, second = (black, white) if code[0] == "S" else (white, black)
        first = rev[first] if code[1] == "W" else first
        second = rev[second] if code[2] == "B" else second
        columns.append(uid(first, second))
    return np.stack(columns, axis=1)


def test_reversed_setup_is_a_fixed_point_free_involution() -> None:
    for i in range(N_FRC):
        j = reversed_setup(i)
        assert j != i
        assert reversed_setup(j) == i
        assert get_chess960_position(j) == get_chess960_position(i)[::-1]


def test_symmetry_types_and_counts() -> None:
    assert symmetry_type(518) == "mirrored"
    assert symmetry_type(498255) == "flipped"
    assert symmetry_type(chess960_to_dfrc_uid(518, 0)) == "asymmetric"
    counts = count_symmetry_types(range(TOTAL))
    assert counts == {"mirrored": 960, "flipped": 960, "asymmetric": 919_680}


def test_sibling_groups_partition_all_positions() -> None:
    members = all_member_ids()
    group = members.min(axis=1)
    for column in range(members.shape[1]):
        assert (group[members[:, column]] == group).all()
    assert (group[group] == group).all()
    _, sizes = np.unique(group, return_counts=True)
    assert sorted(set(sizes)) == [4, 8]
    assert (sizes == 8).sum() == LARGE_GROUPS
    assert (sizes == 4).sum() == SMALL_GROUPS
    assert sizes.sum() == TOTAL


def test_sibling_group_of_matches_the_vectorised_partition() -> None:
    members = all_member_ids()
    rng = random.Random(0)
    for dfrc_id in [*rng.sample(range(TOTAL), 300), *range(0, N_FRC, 7)]:
        group = sibling_group_of(dfrc_id)
        assert group.members == tuple(sorted(set(members[dfrc_id].tolist())))
        assert group.group_id == group.members[0] == group_id(dfrc_id)
        assert dfrc_id in group.members


def test_small_groups_hold_two_mirrored_and_two_flipped() -> None:
    group_ids = {group_id(i) for i in range(N_FRC)}
    assert len(group_ids) == SMALL_GROUPS
    for gid in group_ids:
        kinds = sorted(symmetry_type(i) for i in sibling_group_of(gid).members)
        assert kinds == ["flipped", "flipped", "mirrored", "mirrored"]


def test_standard_sibling_group() -> None:
    group = sibling_group_of(518)
    assert group.members == (518, 534, 498255, 513584)
    assert dict(group.codes) == {
        "---": 518,
        "--B": 498255,
        "-W-": 513584,
        "-WB": 534,
        "S--": 518,
        "S-B": 498255,
        "SW-": 513584,
        "SWB": 534,
    }
    assert [operation_code(i) for i in members_in_code_order(group)] == [
        "---",
        "--B",
        "-W-",
        "-WB",
    ]
    assert [symmetry_type(i) for i in group.members] == [
        "mirrored",
        "mirrored",
        "flipped",
        "flipped",
    ]


def test_asymmetric_sibling_group_example() -> None:
    expected = {497722, 498680, 513066, 514024, 1477, 1493, 921159, 921175}
    for dfrc_id in expected:
        group = sibling_group_of(dfrc_id)
        assert set(group.members) == expected
        assert group.group_id == 1477
    assert sibling_group_of(chess960_to_dfrc_uid(518, 0)).group_id == 1477


def test_operation_codes_reproduce_members_from_the_group_id() -> None:
    for dfrc_id in (1477, 518, 40279, 700_000):
        group = sibling_group_of(dfrc_id)
        white, black = dfrc_to_chess960_uids(group.group_id)
        assert operation_code(group.group_id) == "---"
        for code, member in group.codes:
            assert chess960_to_dfrc_uid(*apply_operation(white, black, code)) == member
        for member in group.members:
            assert dict(group.codes)[operation_code(member)] == member
