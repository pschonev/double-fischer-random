import functools
import random
from collections.abc import Sequence
from collections.abc import Set as AbstractSet
from typing import Final, Literal

from dfrc_analysis.positions.diversity import (
    select_diverse_groups,
    select_diverse_sibling_groups,
)
from dfrc_analysis.positions.positions import N_FRC, chess960_to_dfrc_uid
from dfrc_analysis.positions.siblings import (
    members_in_code_order,
    reversed_setup,
    sibling_group_of,
)
from dfrc_analysis.runs.plan import STANDARD_ID, TOTAL_POSITIONS

Strategy = Literal["diverse", "random"]
Mix = tuple[int, int, int]  # percent of mirrored, flipped, asymmetric

DEFAULT_MIX: Final[Mix] = (25, 25, 50)
DEFAULT_CANDIDATES: Final[int] = 20_000
LARGE_GROUP_SIZE: Final[int] = 8
MIX_TOTAL: Final[int] = 100


def validate_mix(mix: Sequence[int]) -> Mix:
    """The mix as three non-negative percentages that sum to 100."""
    if len(mix) != len(DEFAULT_MIX) or min(mix) < 0 or sum(mix) != MIX_TOTAL:
        raise ValueError(
            f"mix must be three non-negative percentages summing to 100, got {list(mix)}",
        )
    return (mix[0], mix[1], mix[2])


def parse_mix(text: str) -> Mix:
    """Parse "25,25,50" (mirrored, flipped, asymmetric percent)."""
    try:
        values = [int(part) for part in text.split(",")]
    except ValueError as error:
        raise ValueError(f"invalid mix {text!r}: expected e.g. 25,25,50") from error
    return validate_mix(values)


def split_quota(count: int, small_percent: int) -> tuple[int, int]:
    """(small, large) counts: small is rounded half up, large takes the rest."""
    small = min(count, (count * small_percent + MIX_TOTAL // 2) // MIX_TOTAL)
    return small, count - small


def type_quotas(count: int, mix: Mix) -> tuple[int, int, int]:
    """Per-type counts: mirrored and flipped rounded half up, asymmetric takes the rest."""
    mirrored, rest = split_quota(count, mix[0])
    flipped = min(rest, split_quota(count, mix[1])[0])
    return mirrored, flipped, rest - flipped


@functools.cache
def _flipped_ids() -> tuple[int, ...]:
    return tuple(chess960_to_dfrc_uid(w, reversed_setup(w)) for w in range(N_FRC))


@functools.cache
def _small_group_ids() -> tuple[int, ...]:
    return tuple(sorted({sibling_group_of(i).group_id for i in range(N_FRC)}))


def _require(available: int, wanted: int, what: str) -> None:
    if wanted > available:
        raise ValueError(f"only {available} unused {what} left, asked for {wanted}")


def _asymmetric_pool(
    banned: AbstractSet[int],
    rng: random.Random,
    size: int,
) -> list[int]:
    """Up to `size` random asymmetric ids outside `banned`."""
    small = set(range(N_FRC)) | set(_flipped_ids())
    free = [i for i in range(TOTAL_POSITIONS) if i not in banned and i not in small]
    return rng.sample(free, min(size, len(free)))


def _sample_positions(
    count: int,
    rng: random.Random,
    banned: AbstractSet[int],
    strategy: Strategy,
    mix: Mix,
    candidates: int,
) -> list[int]:
    quotas = type_quotas(count, mix)
    pool_size = max(candidates, quotas[2]) if strategy == "diverse" else quotas[2]
    pools = [
        [i for i in range(N_FRC) if i not in banned],
        [i for i in _flipped_ids() if i not in banned],
        _asymmetric_pool(banned, rng, pool_size),
    ]
    names = ("mirrored", "flipped", "asymmetric")
    for name, quota, pool in zip(names, quotas, pools, strict=True):
        _require(len(pool), quota, f"{name} positions")
    if strategy == "diverse":
        return select_diverse_groups(quotas, pools, banned, rng)
    picks = [
        i for q, pool in zip(quotas, pools, strict=True) for i in rng.sample(pool, q)
    ]
    rng.shuffle(picks)
    return picks


def _large_group_pool(
    banned: AbstractSet[int],
    rng: random.Random,
    size: int,
) -> list[int]:
    """Up to `size` random 8-member sibling groups (group ids) without a banned member."""
    order = list(range(TOTAL_POSITIONS))
    rng.shuffle(order)
    pool: dict[int, None] = {}
    for dfrc_id in order:
        if len(pool) == size:
            break
        group = sibling_group_of(dfrc_id)
        if len(group.members) == LARGE_GROUP_SIZE and banned.isdisjoint(
            group.members,
        ):
            pool[group.group_id] = None
    return list(pool)


def _sample_groups(
    count: int,
    rng: random.Random,
    banned: AbstractSet[int],
    strategy: Strategy,
    mix: Mix,
    candidates: int,
) -> list[int]:
    small_quota, large_quota = split_quota(count, mix[0] + mix[1])
    small_pool = [
        g for g in _small_group_ids() if banned.isdisjoint(sibling_group_of(g).members)
    ]
    pool_size = max(candidates, large_quota) if strategy == "diverse" else large_quota
    large_pool = _large_group_pool(banned, rng, pool_size)
    _require(len(small_pool), small_quota, "mirrored/flipped sibling groups")
    _require(len(large_pool), large_quota, "asymmetric sibling groups")
    if strategy == "diverse":
        return select_diverse_sibling_groups(
            (small_quota, large_quota),
            (small_pool, large_pool),
            banned,
            rng,
        )
    group_ids = [
        *rng.sample(small_pool, small_quota),
        *rng.sample(large_pool, large_quota),
    ]
    rng.shuffle(group_ids)
    return group_ids


def sample_ids(
    count: int,
    seed: int,
    excluded: AbstractSet[int],
    *,
    include_standard: bool = False,
    strategy: Strategy = "diverse",
    mix: Mix = DEFAULT_MIX,
    siblings: bool = False,
    candidates: int = DEFAULT_CANDIDATES,
) -> list[int]:
    """Ids for a run, none in `excluded`; with `siblings`, `count` is the number of sibling groups.

    Types follow `mix`; `diverse` keeps picks far from each other and from `excluded`.
    The standard position (its sibling group with `siblings`) leads if wanted and free.
    """
    if count < 1:
        raise ValueError("sample size must be at least 1")
    if candidates < 1:
        raise ValueError("candidates must be at least 1")
    validate_mix(mix)
    rng = random.Random(seed)
    standard = sibling_group_of(STANDARD_ID)
    lead_ids = standard.members if siblings else (STANDARD_ID,)
    leading = include_standard and set(excluded).isdisjoint(lead_ids)
    banned = set(excluded) | (set(lead_ids) if leading else set())
    wanted = count - int(leading)
    if siblings:
        group_ids = (
            _sample_groups(wanted, rng, banned, strategy, mix, candidates)
            if wanted
            else []
        )
        if leading:
            group_ids = [standard.group_id, *group_ids]
        return [
            i
            for group_id in group_ids
            for i in members_in_code_order(sibling_group_of(group_id))
        ]
    picks = (
        _sample_positions(wanted, rng, banned, strategy, mix, candidates)
        if wanted
        else []
    )
    return [*([STANDARD_ID] if leading else []), *picks]
