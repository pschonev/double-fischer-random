import json
import math
from datetime import date
from pathlib import Path

import msgspec
import pytest

from candidates.models import (
    Format,
    Params,
    Performance,
    PerformanceRecord,
    to_performance,
)
from candidates.scoring import (
    atpr,
    pooled_tpr,
    raw_tpr,
    rating_difference,
    score_event,
    score_player,
    weight,
)

WINDOW_END = date(2026, 12, 12)
OLD = date(2025, 6, 1)
RECENT = date(2026, 6, 1)
TAIL = date(2025, 9, 12)
PARITY_FIXTURE = Path(__file__).parent / "fixtures" / "candidates_parity.json"
TAIL_WEIGHT_AGE = 456


def perf(
    tid: str,
    end: date,
    fmt: Format,
    score: float,
    opp: float,
    games: int = 9,
    tar: float | None = None,
    *,
    team: bool = False,
) -> Performance:
    return Performance(tid, tid, end, fmt, games, score, opp, tar, None, team)


def test_atpr_hand_computed_example():
    # N=9, S=6, opp 2700, d=2, R0=2600: N_eff=11, p=7/11,
    # R_eff=29500/11=2681.818, delta=-400*log10(4/7)=97.215
    event = perf("t", RECENT, "open", 6.0, 2700.0)
    assert atpr(event, Params()) == pytest.approx(2779.03, abs=0.01)


def test_atpr_tar_bonus_applies_above_2650_only():
    event = perf("t", RECENT, "closed", 6.0, 2700.0, tar=2750.0)
    base = atpr(event, Params())
    assert atpr(event, Params(alpha=0.1)) == pytest.approx(base + 10.0)
    low_tar = perf("t", RECENT, "closed", 6.0, 2700.0, tar=2600.0)
    assert atpr(low_tar, Params(alpha=0.3)) == pytest.approx(atpr(low_tar, Params()))


@pytest.mark.parametrize("score", [0.0, 9.0])
@pytest.mark.parametrize("d", [0.0, 1.0, 2.0, 5.0])
def test_extreme_scores_are_finite(score: float, d: float):
    event = perf("t", RECENT, "open", score, 2650.0)
    assert math.isfinite(atpr(event, Params(d=d)))
    assert math.isfinite(raw_tpr(event))
    result = score_player([event], WINDOW_END, Params(d=d, min_open=0))
    assert math.isfinite(result.score)
    assert result.tpr_12m is None or math.isfinite(result.tpr_12m)


def test_zero_virtual_draws_clamp_p():
    perfect = perf("t", RECENT, "open", 9.0, 2650.0)
    clamped = 2650.0 + rating_difference(0.99)
    assert atpr(perfect, Params(d=0.0)) == pytest.approx(clamped)
    assert raw_tpr(perfect) == pytest.approx(clamped)
    zero = perf("t", RECENT, "open", 0.0, 2650.0)
    assert atpr(zero, Params(d=0.0)) == pytest.approx(2650.0 + rating_difference(0.01))


def test_weight_is_flat_then_linear_then_zero():
    params = Params()
    assert weight(0, params) == 1.0
    assert weight(365, params) == 1.0
    assert weight(366, params) == pytest.approx(1.0 - 0.75 / 182.625)
    assert weight(TAIL_WEIGHT_AGE, params) == pytest.approx(0.50308, abs=1e-4)
    assert weight(548, params) == 0.0
    assert weight(-1, params) == 0.0
    assert weight(366, Params(tail_months=0)) == 0.0
    assert weight(365, Params(tail_months=0)) == 1.0


def test_tail_event_is_shrunk_towards_the_anchor():
    event = perf("t", TAIL, "closed", 7.5, 2750.0)
    scored = score_event(event, WINDOW_END, Params())
    assert scored.status == "counted"
    assert scored.weight == pytest.approx(0.50308, abs=1e-4)
    expected = 2600.0 + scored.weight * (scored.atpr - 2600.0)
    assert scored.rating == pytest.approx(expected)
    assert scored.rating < scored.atpr


def test_old_cap_limits_old_slots():
    old = [
        perf(f"o{i}", OLD, "open", s, 2700.0) for i, s in enumerate([8, 7.5, 7, 6.5])
    ]
    recent = [perf(f"r{i}", RECENT, "open", 5.0, 2700.0) for i in range(4)]
    params = Params(window_months=24, tail_months=0, k=6, max_old=2, min_open=0)
    result = score_player(old + recent, WINDOW_END, params)
    counted = {e.perf.tournament_id for e in result.counted}
    assert counted == {"o0", "o1", "r0", "r1", "r2", "r3"}
    statuses = {e.perf.tournament_id: e.status for e in result.dropped}
    assert statuses == {"o2": "old_cap", "o3": "old_cap"}


def test_reserved_open_slot_is_filled_by_baseline_not_closed_events():
    open_event = perf("open", RECENT, "open", 4.0, 2650.0)
    scores = [7.0, 6.5, 6.0, 5.5, 5.0, 4.5]
    closed = [perf(f"c{i}", RECENT, "closed", s, 2750.0) for i, s in enumerate(scores)]
    params = Params(min_open=2)
    result = score_player([open_event, *closed], WINDOW_END, params)
    assert result.baseline_slots == 1
    assert {e.perf.tournament_id for e in result.counted} == {"open", "c0", "c1", "c2"}
    dropped = {e.perf.tournament_id: e.status for e in result.dropped}
    assert dropped == {"c3": "below_top_k", "c4": "below_top_k", "c5": "below_top_k"}
    rated = [e.rating for e in result.counted]
    assert result.score == pytest.approx((sum(rated) + params.baseline) / params.k)


def test_open_quota_displaces_better_closed_events():
    opens = [
        perf(f"o{i}", RECENT, "open", s, 2620.0) for i, s in enumerate([4, 3.5, 3])
    ]
    scores = [7.0, 6.5, 6.0, 5.5, 5.0]
    closed = [perf(f"c{i}", RECENT, "closed", s, 2750.0) for i, s in enumerate(scores)]
    result = score_player([*opens, *closed], WINDOW_END, Params(min_open=2))
    counted = {e.perf.tournament_id for e in result.counted}
    assert counted == {"o0", "o1", "c0", "c1", "c2"}
    assert result.baseline_slots == 0


def test_too_few_events_fill_with_baseline():
    events = [
        perf("a", RECENT, "open", 6.0, 2700.0),
        perf("b", RECENT, "closed", 6.0, 2750.0),
    ]
    params = Params(min_open=0)
    result = score_player(events, WINDOW_END, params)
    ratings = atpr(events[0], params) + atpr(events[1], params)
    assert result.baseline_slots == 3
    assert result.score == pytest.approx((ratings + 3 * params.baseline) / params.k)


def test_no_events_scores_baseline():
    result = score_player([], WINDOW_END, Params())
    assert result.score == Params().baseline
    assert result.avg_opposition is None
    assert result.tpr_12m is None


@pytest.mark.parametrize(
    ("event", "status"),
    [
        (perf("g", RECENT, "open", 4.0, 2700.0, games=6), "min_games"),
        (perf("g", RECENT, "open", 4.0, 2700.0, games=7), "counted"),
        (perf("o", RECENT, "open", 4.0, 2499.9), "open_floor"),
        (perf("o", RECENT, "open", 4.0, 2500.0), "counted"),
        (perf("c", RECENT, "closed", 4.0, 2649.9), "closed_floor"),
        (perf("c", RECENT, "closed", 4.0, 2650.0), "counted"),
        (perf("w", date(2024, 10, 1), "open", 4.0, 2700.0), "outside_window"),
        (perf("m", RECENT, "closed", 4.0, 2700.0, team=True), "counted"),
    ],
)
def test_eligibility(event: Performance, status: str):
    assert score_event(event, WINDOW_END, Params()).status == status


def test_team_event_is_excluded_when_toggled_off():
    event = perf("m", RECENT, "closed", 4.0, 2700.0, team=True)
    result = score_event(event, WINDOW_END, Params(include_team=False))
    assert result.status == "team_event"


def test_defaults():
    params = Params()
    assert params.min_open == 1
    assert (params.open_floor, params.closed_floor) == (2500.0, 2650.0)
    assert params.include_team is True


def test_old_flag_boundary():
    recent = score_event(
        perf("a", date(2025, 12, 12), "open", 4, 2700), WINDOW_END, Params()
    )
    older = score_event(
        perf("b", date(2025, 12, 11), "open", 4, 2700), WINDOW_END, Params()
    )
    assert (recent.old, older.old) == (False, True)


def test_pooled_tpr_is_none_below_nine_games():
    events = [perf("a", RECENT, "open", 3.0, 2650.0, games=8)]
    assert pooled_tpr(events, WINDOW_END, Params()) is None


def test_pooled_tpr_ignores_floors_and_pools_games():
    low = perf("a", RECENT, "open", 4.5, 2400.0)
    high = perf("b", date(2026, 9, 1), "closed", 4.5, 2800.0)
    assert pooled_tpr([low, high], WINDOW_END, Params()) == pytest.approx(2600.0)


def _load_cases(name: str) -> tuple[date, list[dict]]:
    fixture = json.loads(PARITY_FIXTURE.read_text())
    return date.fromisoformat(fixture["window_end"]), fixture[name]


def _performances(raw: list[dict]) -> list[Performance]:
    records = msgspec.convert(raw, list[PerformanceRecord])
    return [to_performance(r) for r in records]


def test_python_matches_parity_fixture():
    window_end, cases = _load_cases("cases")
    for case in cases:
        params = Params(**case["params"])
        result = score_player(_performances(case["performances"]), window_end, params)
        expected = case["expected"]
        name = case["name"]
        assert result.score == pytest.approx(expected["score"], abs=0.01), name
        assert result.baseline_slots == expected["baseline_slots"], name
        assert result.avg_opposition == pytest.approx(
            expected["avg_opposition"], abs=0.01
        ), name
        counted = sorted(e.perf.tournament_id for e in result.counted)
        assert counted == sorted(expected["counted"]), name
        dropped = {e.perf.tournament_id: e.status for e in result.dropped}
        assert dropped == expected["dropped"], name


def test_python_matches_parity_fixture_pooled_tpr():
    window_end, cases = _load_cases("tpr_cases")
    for case in cases:
        params = Params(**case["params"])
        result = pooled_tpr(_performances(case["performances"]), window_end, params)
        expected = case["expected_tpr_12m"]
        if expected is None:
            assert result is None, case["name"]
        else:
            assert result == pytest.approx(expected, abs=0.01), case["name"]
