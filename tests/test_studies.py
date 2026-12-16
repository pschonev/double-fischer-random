import random
from pathlib import Path

import msgspec
import polars as pl
import pytest

from dfrc_analysis.studies.cli import write_report
from dfrc_analysis.studies.depth import (
    DepthJob,
    DepthRecord,
    Rank,
    best_rows,
    compare_to_deepest,
    depth_jobs,
    depth_report,
    record_job,
    repeat_noise,
)
from dfrc_analysis.studies.s2 import S2Columns, S2Position, load_s2
from dfrc_analysis.studies.selfplay import (
    Adjudication,
    GameJob,
    GameRecord,
    adjudicate,
    game_jobs,
    game_seed,
    pick_opening_move,
    selfplay_report,
    wilson_interval,
)
from dfrc_analysis.studies.store import (
    StudyManifest,
    append_record,
    load_study,
    pending,
    read_records,
    results_path,
)

STUDIES_DIR = Path(__file__).parent.parent / "studies"


def depth_record(
    id_: int,
    depth: int,
    cp: int,
    *,
    move: str = "e2e4",
    repeat: int = 0,
    nodes: int = 1000,
) -> DepthRecord:
    return DepthRecord(
        id=id_,
        depth=depth,
        repeat=repeat,
        ranks=(Rank(move, cp, None),),
        nodes=nodes,
        time_s=1.0,
        seldepth=depth + 5,
        engine="Stockfish test",
    )


def game_record(id_: int, game: int, result: str, strength: str = "strong") -> GameRecord:
    return GameRecord(
        id=id_,
        strength=strength,
        game=game,
        seed=game,
        nodes=1000,
        result=result,
        termination="resign",
        plies=40,
        opening=("e2e4",),
        random_moves=("e2e4",),
        engine="Stockfish test",
    )


def s2_position(cp: int, sw: int, sb: int) -> S2Position:
    return S2Position(cp=cp, mate=None, sw=sw, sb=sb)


def test_study_manifests_load() -> None:
    depth = load_study("depth-1", STUDIES_DIR)
    selfplay = load_study("selfplay-1", STUDIES_DIR)
    assert (len(depth.ids), len(selfplay.ids)) == (50, 30)
    assert len(set(depth.ids)) == 50


def test_depth_jobs_run_cheap_searches_first_then_band_only_depth_40() -> None:
    s2 = {1: s2_position(30, 0, 0), 2: s2_position(5, 0, 0), 3: s2_position(-50, 0, 0)}
    jobs = depth_jobs([1, 2, 3], s2, "subset")
    assert jobs[:3] == [DepthJob(i, 35, 0) for i in (1, 2, 3)]
    assert jobs[3:6] == [DepthJob(i, 30, 0) for i in (1, 2, 3)]
    assert jobs[6:9] == [DepthJob(i, 30, 1) for i in (1, 2, 3)]
    assert jobs[9:15] == [DepthJob(i, d, 0) for d in (25, 20) for i in (1, 2, 3)]
    assert jobs[15:] == [DepthJob(1, 40, 0), DepthJob(3, 40, 0)]


def test_depth_all_adds_only_missing_reference_searches(tmp_path: Path) -> None:
    s2 = {1: s2_position(30, 0, 0), 2: s2_position(5, 0, 0)}
    path = tmp_path / "depth.jsonl"
    for record in (depth_record(1, 40, 20), depth_record(1, 35, 20)):
        append_record(path, record)
    done = {record_job(r) for r in read_records(path, DepthRecord)}
    remaining = pending(depth_jobs([1, 2], s2, "all"), done)
    assert DepthJob(1, 40, 0) not in remaining
    assert DepthJob(1, 35, 0) not in remaining
    assert remaining[-1] == DepthJob(2, 40, 0)
    assert len(remaining) == 12 - 2


def test_game_jobs_start_with_the_costliest_strength() -> None:
    jobs = game_jobs([7, 8], 2, {"weak": 2_000, "strong": 100_000})
    assert jobs[:4] == [
        GameJob(7, "strong", 0),
        GameJob(8, "strong", 0),
        GameJob(7, "strong", 1),
        GameJob(8, "strong", 1),
    ]
    assert len(jobs) == 8


def test_game_seed_is_stable_and_distinct() -> None:
    job = GameJob(518, "weak", 3)
    assert game_seed(job) == game_seed(GameJob(518, "weak", 3))
    assert game_seed(job) != game_seed(GameJob(518, "weak", 4))
    assert game_seed(job) != game_seed(GameJob(518, "strong", 3))


def test_opening_choice_is_reproducible_and_within_margin() -> None:
    scores = [("a", 40), ("b", 30), ("c", 15), ("d", -60)]
    picks = [pick_opening_move(scores, 25, random.Random(seed)) for seed in range(200)]
    assert picks == [pick_opening_move(scores, 25, random.Random(s)) for s in range(200)]
    assert set(picks) == {"a", "b", "c"}


def run_adjudication(scores: list[int], first_ply: int = 0) -> tuple[str, str] | None:
    state = Adjudication()
    for ply, score in enumerate(scores, start=first_ply):
        state, verdict = adjudicate(state, ply, score)
        if verdict is not None:
            return verdict
    return None


def test_resign_needs_four_consecutive_decisive_plies() -> None:
    assert run_adjudication([1200, 1100, 1000, 1300]) == ("1-0", "resign")
    assert run_adjudication([-1200, -1100, -1000, -1300]) == ("0-1", "resign")
    assert run_adjudication([10_000, 10_000, 10_000, 10_000]) == ("1-0", "resign")
    assert run_adjudication([1200, 1100, 900, 1300, 1200, 1100]) is None
    assert run_adjudication([1200, 1200, -1200, -1200, -1200]) is None


def test_draw_adjudication_only_after_ply_80() -> None:
    quiet = [0] * 10
    assert run_adjudication(quiet, first_ply=81) == ("1/2-1/2", "draw_adjudication")
    assert run_adjudication(quiet, first_ply=40) is None
    assert run_adjudication([0] * 9 + [50] + [0] * 9, first_ply=81) is None


def test_wilson_interval() -> None:
    low, high = wilson_interval(50, 100)
    assert low == pytest.approx(0.4038, abs=1e-3)
    assert high == pytest.approx(0.5962, abs=1e-3)
    low, high = wilson_interval(0, 10)
    assert low == pytest.approx(0, abs=1e-9)
    assert high == pytest.approx(0.2775, abs=1e-3)


def test_depth_statistics_against_deepest_depth() -> None:
    records = [
        *(depth_record(1, d, cp) for d, cp in ((20, 50), (25, 40), (30, 30), (35, 30), (40, 20))),
        depth_record(1, 30, 36, repeat=1, nodes=999),
        *(depth_record(2, d, 10) for d in (20, 25, 35, 40)),
        depth_record(2, 30, 60, move="d2d4"),
        depth_record(2, 30, 60, repeat=1),
        *(depth_record(3, d, 0) for d in (20, 25, 30, 35)),
    ]
    frame = best_rows(records)
    stats = compare_to_deepest(frame.filter(pl.col("repeat") == 0))
    at_30 = stats.filter(pl.col("depth") == 30).row(0, named=True)
    assert at_30["n"] == 3
    assert at_30["median_dcp"] == 10
    assert at_30["same_move"] == 2
    assert at_30["flips_25"] == 2
    assert at_30["flips_50"] == 1
    assert 40 not in stats["depth"].to_list()
    noise = repeat_noise(frame).row(0, named=True)
    assert (noise["n"], noise["median_dcp"], noise["identical"]) == (2, 3, 1)


def test_depth_report_states_coverage_and_flips() -> None:
    manifest = StudyManifest("depth-t", "a note", (1, 2, 3))
    records = [
        *(depth_record(1, d, cp) for d, cp in ((30, 30), (40, 20))),
        depth_record(1, 30, 36, repeat=1),
        depth_record(2, 40, 10),
        depth_record(2, 30, 60),
        depth_record(2, 30, 60, repeat=1),
        depth_record(3, 30, 0),
        depth_record(3, 35, 0),
    ]
    text = depth_report(records, manifest, "2026-12-16")
    assert "Depth 40 is available for 2 of 3 ids" in text
    assert "Depth 30 changes the +-25 verdict for 2 of 3 positions" in text
    assert "Repeat noise at depth 30: median 3.0 cp" in text
    assert "Date: 2026-12-16" in text


def test_depth_report_without_results() -> None:
    text = depth_report([], StudyManifest("depth-t", "n", (1,)), "2026-12-16")
    assert "No results yet." in text


def test_selfplay_report_scores_and_correlation() -> None:
    manifest = StudyManifest("sp-t", "a note", (1, 2, 3))
    s2 = {1: s2_position(50, 10, 20), 2: s2_position(0, 50, 40), 3: s2_position(-50, 90, 30)}
    games = [
        *(game_record(1, g, "1-0") for g in range(4)),
        *(game_record(2, g, "1/2-1/2" if g < 2 else "1-0") for g in range(4)),
        *(game_record(3, g, "0-1") for g in range(4)),
    ]
    text = selfplay_report(games, manifest, s2, "2026-12-16")
    assert "strong: 12 games, White score 58%, draws 17%, decisive 83%." in text
    assert "excludes 50% for 2 of 3 ids" in text
    assert "S2 root cp vs White score: Spearman rho +1.00 over 3 ids" in text


def test_write_report_packs_and_reports_both_studies(tmp_path: Path) -> None:
    s2_path = tmp_path / "positions.json"
    s2_path.write_bytes(
        msgspec.json.encode(
            S2Columns([1, 2], [30, None], [None, 3], [10, None], [None, 40]),
        ),
    )
    assert load_s2(s2_path)[2] == S2Position(None, 3, None, 40)

    depth = StudyManifest("depth-t", "n", (1,))
    depth_path = results_path("depth-t", tmp_path)
    for record in (depth_record(1, 30, 30), depth_record(1, 40, 20)):
        append_record(depth_path, record)
    report = write_report(depth, tmp_path, s2_path)
    assert report.read_text().startswith("# depth-t")
    packed = pl.read_parquet(depth_path.with_suffix(".parquet"))
    assert packed.height == 2
    assert packed["ranks"][0][0]["move"] == "e2e4"

    selfplay = StudyManifest("sp-t", "n", (1, 2))
    games_path = results_path("sp-t", tmp_path)
    for record in (game_record(1, 0, "1-0"), game_record(2, 0, "1/2-1/2", "weak")):
        append_record(games_path, record)
    report = write_report(selfplay, tmp_path, s2_path)
    assert "## weak" in report.read_text()
    assert pl.read_parquet(games_path.with_suffix(".parquet")).height == 2
