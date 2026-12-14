import functools
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Final, Literal

from dfrc_analysis.positions.positions import (
    N_FRC,
    chess960_to_dfrc_uid,
    dfrc_to_chess960_uids,
    get_chess960_position,
    get_scharnagl_number,
)

SymmetryType = Literal["mirrored", "flipped", "asymmetric"]
OperationCode = str

SYMMETRY_TYPES: Final[tuple[SymmetryType, ...]] = (
    "mirrored",
    "flipped",
    "asymmetric",
)
OPERATION_CODES: Final[tuple[OperationCode, ...]] = (
    "---",
    "--B",
    "-W-",
    "-WB",
    "S--",
    "S-B",
    "SW-",
    "SWB",
)
SIBLING_CACHE_SIZE: Final[int] = 1 << 16


@dataclass(frozen=True)
class SiblingGroup:
    """All positions reachable from each other by swap and reverse operations."""

    group_id: int
    members: tuple[int, ...]  # distinct ids, sorted
    codes: tuple[tuple[OperationCode, int], ...]  # (code, id) in OPERATION_CODES order


@functools.cache
def _reversed_table() -> tuple[int, ...]:
    return tuple(
        get_scharnagl_number(get_chess960_position(i)[::-1]) for i in range(N_FRC)
    )


def reversed_setup(setup_id: int) -> int:
    """Chess960 index of the setup read right to left."""
    if not 0 <= setup_id < N_FRC:
        raise ValueError(f"chess960 index not 0 <= {setup_id} < {N_FRC}")
    return _reversed_table()[setup_id]


def symmetry_type(dfrc_id: int) -> SymmetryType:
    """Mirrored (same setups), flipped (Black's setup reversed) or asymmetric."""
    white, black = dfrc_to_chess960_uids(dfrc_id)
    if white == black:
        return "mirrored"
    if black == reversed_setup(white):
        return "flipped"
    return "asymmetric"


def count_symmetry_types(ids: Iterable[int]) -> dict[SymmetryType, int]:
    """Number of ids per symmetry type, with zeros for absent types."""
    counts = Counter(symmetry_type(i) for i in ids)
    return {kind: counts[kind] for kind in SYMMETRY_TYPES}


def apply_operation(white: int, black: int, code: OperationCode) -> tuple[int, int]:
    """Setups (white, black) after applying operation `code` to a (white, black) pair."""
    first, second = (black, white) if code[0] == "S" else (white, black)
    if code[1] == "W":
        first = reversed_setup(first)
    if code[2] == "B":
        second = reversed_setup(second)
    return first, second


def _coded_ids(dfrc_id: int) -> tuple[tuple[OperationCode, int], ...]:
    white, black = dfrc_to_chess960_uids(dfrc_id)
    return tuple(
        (code, chess960_to_dfrc_uid(*apply_operation(white, black, code)))
        for code in OPERATION_CODES
    )


@functools.lru_cache(maxsize=SIBLING_CACHE_SIZE)
def sibling_group_of(dfrc_id: int) -> SiblingGroup:
    """Sibling group of a position; its group id is the smallest member id."""
    codes = _coded_ids(dfrc_id)
    group_id = min(i for _, i in codes)
    if group_id != dfrc_id:
        codes = _coded_ids(group_id)
    return SiblingGroup(group_id, tuple(sorted({i for _, i in codes})), codes)


def group_id(dfrc_id: int) -> int:
    """Smallest id in the position's sibling group."""
    return sibling_group_of(dfrc_id).group_id


def operation_code(dfrc_id: int) -> OperationCode:
    """First code in OPERATION_CODES that reaches this position from its group id."""
    return next(code for code, i in sibling_group_of(dfrc_id).codes if i == dfrc_id)


def members_in_code_order(group: SiblingGroup) -> tuple[int, ...]:
    """Distinct member ids in OPERATION_CODES order, group id first."""
    return tuple(dict.fromkeys(i for _, i in group.codes))
