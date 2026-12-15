"""Reference ATPR and Best-k engine; web/src/candidates/scoring.ts mirrors it exactly."""

import math
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import replace
from datetime import date
from itertools import accumulate

from candidates.models import Params, Performance, PlayerScore, ScoredEvent, Status

P_MIN = 0.01
P_MAX = 0.99
TAR_FLOOR = 2650.0
OLD_DAYS = 365
TPR_MIN_GAMES = 9
DAYS_PER_MONTH = 30.4375

type Combo = tuple[int, int, int, int]


def rating_difference(p: float) -> float:
    """Logistic rating difference for expected score p in (0, 1)."""
    return -400.0 * math.log10(1.0 / p - 1.0)


def clamp_p(p: float) -> float:
    return min(P_MAX, max(P_MIN, p))


def raw_tpr(perf: Performance) -> float:
    """Plain logistic tournament performance rating, p clamped to [0.01, 0.99]."""
    return perf.avg_opp_rating + rating_difference(clamp_p(perf.score / perf.games))


def atpr(perf: Performance, params: Params) -> float:
    """Shrunk rating (virtual draws at the anchor) plus the optional TAR bonus."""
    n_eff = perf.games + params.d
    p = (perf.score + 0.5 * params.d) / n_eff
    if params.d == 0:
        p = clamp_p(p)
    r_eff = (perf.games * perf.avg_opp_rating + params.d * params.anchor) / n_eff
    bonus = 0.0 if perf.tar is None else params.alpha * max(0.0, perf.tar - TAR_FLOOR)
    return r_eff + rating_difference(p) + bonus


def pooled_tpr(
    performances: Sequence[Performance], window_end: date, params: Params,
) -> float | None:
    """Naive TPR over all games of the last 365 days, floors ignored; None if under 9 games."""
    recent = [
        p
        for p in performances
        if 0 <= (window_end - p.end_date).days <= OLD_DAYS
        and (params.include_team or not p.team)
    ]
    games = sum(p.games for p in recent)
    if games < TPR_MIN_GAMES:
        return None
    mean_opp = sum(p.games * p.avg_opp_rating for p in recent) / games
    score = sum(p.score for p in recent)
    return mean_opp + rating_difference(clamp_p(score / games))


def weight(age_days: int, params: Params) -> float:
    """Recency weight: 1 inside the window, linear to 0 over the tail, 0 beyond."""
    window = params.window_months * DAYS_PER_MONTH
    tail = params.tail_months * DAYS_PER_MONTH
    if age_days < 0:
        return 0.0
    if age_days <= window:
        return 1.0
    if age_days >= window + tail:
        return 0.0
    return 1.0 - (age_days - window) / tail


def ineligible_reason(perf: Performance, params: Params) -> Status | None:
    if perf.team and not params.include_team:
        return "team_event"
    if perf.games < params.min_games:
        return "min_games"
    if perf.format == "open" and perf.avg_opp_rating < params.open_floor:
        return "open_floor"
    if perf.format == "closed" and perf.avg_opp_rating < params.closed_floor:
        return "closed_floor"
    return None


def score_event(perf: Performance, window_end: date, params: Params) -> ScoredEvent:
    """Rate one event; status is 'counted' when eligible, otherwise why it is out."""
    age = (window_end - perf.end_date).days
    w = weight(age, params)
    full = atpr(perf, params)
    status: Status = (
        "outside_window" if w == 0.0 else (ineligible_reason(perf, params) or "counted")
    )
    return ScoredEvent(
        perf=perf,
        weight=w,
        old=age > OLD_DAYS,
        atpr=full,
        rating=params.anchor + w * (full - params.anchor),
        raw_tpr=raw_tpr(perf),
        status=status,
    )


def _ranked(events: Iterable[ScoredEvent]) -> list[ScoredEvent]:
    return sorted(events, key=lambda e: e.rating, reverse=True)


def _combos(sizes: Sequence[int], cap: int, n: int, need_open: int) -> Iterator[Combo]:
    """Feasible (old open, old closed, recent open, recent closed) pick counts."""
    old_open, old_closed, new_open, new_closed = sizes
    for a in range(min(cap, old_open) + 1):
        for b in range(min(cap - a, old_closed) + 1):
            for c in range(new_open + 1):
                e = n - a - b - c
                if 0 <= e <= new_closed and a + c >= need_open:
                    yield a, b, c, e


def select_slots(eligible: Sequence[ScoredEvent], params: Params) -> list[ScoredEvent]:
    """Best events under the old-event cap and open quota; unmet quota stays baseline."""
    classes = [
        _ranked(e for e in eligible if e.old == old and e.perf.format == fmt)
        for old, fmt in (
            (True, "open"),
            (True, "closed"),
            (False, "open"),
            (False, "closed"),
        )
    ]
    sizes = [len(c) for c in classes]
    prefixes = [list(accumulate((e.rating for e in c), initial=0.0)) for c in classes]
    cap = params.max_old
    required = min(params.min_open, params.k)
    open_reachable = sizes[2] + min(sizes[0], cap)
    missing = max(0, required - open_reachable)
    selectable = sizes[2] + sizes[3] + min(sizes[0] + sizes[1], cap)
    n = min(params.k - missing, selectable)
    combos = _combos(sizes, cap, n, required - missing)
    best = max(
        combos,
        key=lambda x: sum(p[i] for p, i in zip(prefixes, x, strict=True)),
    )
    return [e for cls, count in zip(classes, best, strict=True) for e in cls[:count]]


def _dropped_status(event: ScoredEvent, old_chosen: int, params: Params) -> Status:
    if event.status != "counted":
        return event.status
    if event.old and old_chosen >= params.max_old:
        return "old_cap"
    return "below_top_k"


def score_player(
    performances: Sequence[Performance], window_end: date, params: Params,
) -> PlayerScore:
    """Mean of the k slots' effective ratings, unfilled slots at the baseline."""
    events = [score_event(p, window_end, params) for p in performances]
    eligible = [e for e in events if e.status == "counted"]
    chosen = _ranked(select_slots(eligible, params))
    chosen_ids = {e.perf.tournament_id for e in chosen}
    old_chosen = sum(1 for e in chosen if e.old)
    dropped = [
        replace(e, status=_dropped_status(e, old_chosen, params))
        for e in events
        if e.perf.tournament_id not in chosen_ids
    ]
    baseline_slots = params.k - len(chosen)
    total = sum(e.rating for e in chosen) + params.baseline * baseline_slots
    opposition = [e.perf.avg_opp_rating for e in chosen]
    return PlayerScore(
        score=total / params.k,
        counted=tuple(chosen),
        dropped=tuple(_ranked(dropped)),
        baseline_slots=baseline_slots,
        avg_opposition=sum(opposition) / len(opposition) if opposition else None,
        tpr_12m=pooled_tpr(performances, window_end, params),
    )
