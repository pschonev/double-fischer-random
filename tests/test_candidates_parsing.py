from datetime import date
from pathlib import Path
from typing import Any

import msgspec
import pytest

from candidates.build_dataset import build_dataset
from candidates.ingest_circuit import parse_points
from candidates.models import Dataset, Overrides, PlayerInfo
from candidates.parse_pgn import (
    Game,
    base_minutes,
    classify_format,
    group_tournaments,
    is_classical_tournament,
    is_excluded_game,
    is_team_event,
    max_fed_share,
    normalize_event,
    parse_games,
    season_key,
    split_headers,
    to_game,
)


def pgn(
    event: str,
    day: str,
    white: str,
    black: str,
    result: str = "1-0",
    site: str = "Testville FIC",
    rnd: str = "1",
    white_elo: int = 2700,
    black_elo: int = 2700,
    white_id: str = "",
    black_id: str = "",
    time_control: str | None = None,
    event_type: str | None = None,
) -> str:
    tags = {
        "Event": event,
        "Site": site,
        "Date": day,
        "Round": rnd,
        "White": white,
        "Black": black,
        "Result": result,
        "WhiteElo": str(white_elo),
        "BlackElo": str(black_elo),
        "WhiteFideId": white_id,
        "BlackFideId": black_id,
    }
    if time_control is not None:
        tags["TimeControl"] = time_control
    if event_type is not None:
        tags["EventType"] = event_type
    header = "\n".join(f'[{name} "{value}"]' for name, value in tags.items())
    return f"{header}\n\n1. e4 e5 2. Nf3 Nc6 {{[%clk 1:30:00]}} 3. Bb5 a6 {result}\n"


def game(event: str, day: str, white: str, black: str, **kwargs: Any) -> Game:
    parsed = to_game(split_headers(pgn(event, day, white, black, **kwargs))[0])
    assert parsed is not None
    return parsed


def swiss_games(event: str, day: str, players: int, rounds: int) -> list[Game]:
    half = players // 2
    return [
        game(event, day, f"P{i}", f"P{half + (i + r) % half}", rnd=str(r + 1))
        for r in range(rounds)
        for i in range(half)
    ]


def round_robin_games(event: str, day: str, names: list[str]) -> list[Game]:
    return [game(event, day, a, b) for i, a in enumerate(names) for b in names[i + 1 :]]


def test_headers_parse_from_multi_game_pgn():
    text = "\n".join(
        [
            pgn(
                "Alpha Open",
                "2026.03.01",
                "Doe, A",
                "Roe, B",
                "1/2-1/2",
                white_id="900001",
                black_id="900002",
            ),
            pgn(
                "Alpha Open",
                "2026.03.02",
                "Roe, B",
                "Poe, C",
                "0-1",
                white_elo=2650,
                black_elo=2610,
            ),
            '[Event "Broken"]\n[Date "2026.??.??"]\n[White "X"]\n[Black "Y"]\n[Result "*"]\n\n1. e4 *\n',
        ]
    )
    assert len(split_headers(text)) == 3
    games = parse_games(text)
    assert len(games) == 2
    first, second = games
    assert (first.white, first.black, first.white_score) == ("Doe, A", "Roe, B", 0.5)
    assert (first.white_id, first.black_id) == ("900001", "900002")
    assert first.day == date(2026, 3, 1)
    assert (second.white_elo, second.black_elo, second.white_score) == (2650, 2610, 0.0)
    assert second.white_id is None


def test_duplicate_games_are_collapsed():
    one = pgn("Alpha Open", "2026.03.01", "Doe, A", "Roe, B")
    assert len(parse_games(one + "\n" + one)) == 1


@pytest.mark.parametrize(
    ("event", "excluded"),
    [
        ("World Rapid Championship", True),
        ("Speed Blitz Cup", True),
        ("FIDE World Bl Team", True),
        ("Fictional Rap Open", True),
        ("Fictional Bundesliga Blitz", True),
        ("Armageddon playoff", True),
        ("Masters Tiebreak", True),
        ("Masters TB", True),
        ("Bullet Open", True),
        ("Freestyle Chess Grand Slam", True),
        ("Fischer Random Showdown", True),
        ("Chess960 Showdown", True),
        ("Fast Classical Open", True),
        ("Fictional 9LX", True),
        ("Fictional Clutch Chess", True),
        ("Esports World Cup", True),
        ("E-Sports Nations", True),
        ("Fictional Speedchess Championship", True),
        ("Fictional SpeedChess Final", True),
        ("Titled Tuesday Early", True),
        ("Fictional Online Cup", True),
        ("TechM GCL 2026", True),
        ("TechM GCL Final 2025", True),
        ("Global Chess League 2026", True),
        ("Gclub Open", False),
        ("Tata Steel Masters", False),
        ("Blackpool Open", False),
        ("Rapidstown Masters", False),
        ("Fictional Open 2960", False),
    ],
)
def test_event_name_exclusions(event: str, excluded: bool):
    assert is_excluded_game(game(event, "2026.03.01", "A", "B")) is excluded


@pytest.mark.parametrize(
    ("site", "excluded"),
    [
        ("chess.com INT", True),
        ("chess.com", True),
        ("Lichess", True),
        ("Internet Online", True),
        ("Testville FIC", False),
        ("Pointe-Noire", False),
        ("Interlaken", False),
    ],
)
def test_online_site_exclusions(site: str, excluded: bool):
    fixture = game("Fictional Open", "2026.03.01", "A", "B", site=site)
    assert is_excluded_game(fixture) is excluded


def _daily_games(time_control: str | None, per_day: int) -> list[Game]:
    return [
        game(
            "Fictional Open",
            f"2026.03.{day:02d}",
            "A",
            f"P{day}-{n}",
            rnd=str(n),
            time_control=time_control,
        )
        for day in range(1, 4)
        for n in range(per_day)
    ]


@pytest.mark.parametrize(
    ("time_control", "per_day", "classical"),
    [
        ("5400+30", 1, True),
        ("90+30", 3, True),
        ("3600+30", 1, True),
        ("900+10", 1, False),
        ("45+30", 1, False),
        ("garbage", 1, True),
        ("garbage", 3, False),
        (None, 1, True),
        (None, 2, True),
        (None, 3, False),
    ],
)
def test_classical_tournament(time_control: str | None, per_day: int, classical: bool):
    tournament = _only_tournament(_daily_games(time_control, per_day))
    assert is_classical_tournament(tournament) is classical


def _tagged_games(time_control: str, count: int) -> list[Game]:
    return [
        game(
            "Fictional Open",
            "2026.03.01",
            "A",
            f"{time_control}-{i}",
            rnd=str(i),
            time_control=time_control,
        )
        for i in range(count)
    ]


def test_time_control_majority_decides_tournament():
    slow_majority = _tagged_games("90+30", 3) + _tagged_games("10+5", 2)
    fast_majority = _tagged_games("90+30", 2) + _tagged_games("10+5", 3)
    assert is_classical_tournament(_only_tournament(slow_majority))
    assert not is_classical_tournament(_only_tournament(fast_majority))


def test_mostly_untagged_tournament_uses_games_per_day():
    tagged = game("Fictional Open", "2026.03.01", "A", "B", time_control="10+5")
    untagged = [
        game("Fictional Open", "2026.03.01", "A", f"U{i}", rnd=str(i + 2))
        for i in range(3)
    ]
    assert not is_classical_tournament(_only_tournament([tagged, *untagged]))


@pytest.mark.parametrize(
    ("time_control", "minutes"),
    [
        ("180+2", 3),
        ("180+1", 3),
        ("300", 5),
        ("180", 3),
        ("90+30", 90),
        ("45+30", 45),
        ("2700+30", 45),
        ("40/5400:1800+30", 90),
        ("40/7200+30:1800+30", 120),
        ("G/90; +30", 90),
        ("120'/40m + 30'/end", 120),
        ("7200", 120),
        ("15 + 10", 15),
        ("90min+30s/move", 90),
        ("100 minutes/40 moves + 40 minutes/rest", 100),
        ("Standard: 90 minutes with 30 second increment from move 1", 90),
        ("3600+30", 60),
        ("4500+30", 75),
        ("-", None),
    ],
)
def test_base_minutes(time_control: str, minutes: float | None):
    assert base_minutes(time_control) == minutes


def test_normalize_event_drops_years_and_ordinals():
    assert normalize_event("Tata Steel Masters 2026") == "tata steel masters"
    assert normalize_event("12th Grand Open") == "grand open"


def test_grouping_merges_month_boundary_and_splits_instances():
    games = [
        game("Border Open 2026", "2026.01.28", "A", "B"),
        game("Border Open 2026", "2026.02.04", "C", "D"),
        game("Border Open 2026", "2026.07.01", "E", "F", site="Testville FIC"),
        game("Other Cup", "2026.01.28", "X", "Y"),
    ]
    tournaments = group_tournaments(games)
    assert len(tournaments) == 3
    border = [t for t in tournaments if t.event_name.startswith("Border")]
    assert sorted(len(t.games) for t in border) == [1, 2]
    merged = next(t for t in border if len(t.games) == 2)
    assert merged.end_date == date(2026, 2, 4)
    assert merged.tournament_id.endswith("2026-02")


def test_grouping_separates_sites():
    games = [
        game("Same Name", "2026.03.01", "A", "B", site="Paris"),
        game("Same Name", "2026.03.01", "C", "D", site="Rome"),
    ]
    assert len(group_tournaments(games)) == 2


def _only_tournament(games: list[Game]):
    (tournament,) = group_tournaments(games)
    return tournament


def _biel_classical() -> list[Game]:
    pairs = [("P1", "P2"), ("P3", "P4"), ("P5", "P6"), ("P1", "P3"), ("P2", "P4")]
    return [
        game("59th Biel GMT Classical", f"2026.07.{20 + i}", w, b, site="Biel SUI")
        for i, (w, b) in enumerate(pairs)
    ]


def _biel_final() -> list[Game]:
    pairs = [("P1", "P2"), ("P3", "P4"), ("P1", "P3")]
    return [
        game("59th Biel GMT Cl Final", f"2026.07.{25 + i}", w, b, site="Biel SUI")
        for i, (w, b) in enumerate(pairs)
    ]


def test_split_sub_event_at_same_site_is_merged():
    tournaments = group_tournaments([*_biel_classical(), *_biel_final()])
    assert len(tournaments) == 1
    assert len(tournaments[0].games) == 8
    assert tournaments[0].end_date == date(2026, 7, 27)


def test_parallel_open_at_same_site_is_not_merged():
    parallel = [
        game("Biel Open", f"2026.07.{20 + i}", f"Q{i}", f"R{i}", site="Biel SUI")
        for i in range(5)
    ]
    tournaments = group_tournaments([*_biel_classical(), *_biel_final(), *parallel])
    assert sorted(len(t.games) for t in tournaments) == [5, 8]


def test_distant_sub_event_is_not_merged():
    late = [
        game("59th Biel GMT Cl Final", f"2026.08.{1 + i}", w, b, site="Biel SUI")
        for i, (w, b) in enumerate([("P1", "P2"), ("P3", "P4")])
    ]
    assert len(group_tournaments([*_biel_classical(), *late])) == 2


def test_round_robin_shape_is_closed():
    t = _only_tournament(
        round_robin_games("Fictional Invitational", "2026.03.01", ["A", "B", "C", "D"])
    )
    assert classify_format(t, {}) == "closed"


def test_marker_names_are_closed():
    t = _only_tournament([game("Sinquefield Cup 2026", "2026.03.01", "A", "B")])
    assert classify_format(t, {}) == "closed"


def test_large_swiss_is_open():
    t = _only_tournament(
        swiss_games("Big Swiss Open", "2026.03.01", players=32, rounds=9)
    )
    assert classify_format(t, {}) == "open"


def test_small_swiss_is_open():
    t = _only_tournament(swiss_games("Small Swiss", "2026.03.01", players=12, rounds=5))
    assert classify_format(t, {}) == "open"


def test_override_wins():
    t = _only_tournament(
        round_robin_games("Fictional Invitational", "2026.03.01", ["A", "B", "C", "D"])
    )
    assert classify_format(t, {t.tournament_id: "open"}) == "open"


@pytest.mark.parametrize(
    ("event", "team"),
    [
        ("World Team Chess Championship", True),
        ("43rd Olympiad Open", True),
        ("Fictional Bundesliga", True),
        ("Fictional Premier League", True),
        ("Liga Fictiva", True),
        ("European Club Cup", True),
        ("4NCL Division 1", True),
        ("TCh-XXX Extraliga", True),
        ("Fictional Masters", False),
        ("Fictional Open", False),
        ("Teamwork Memorial", False),
    ],
)
def test_team_event_heuristic(event: str, team: bool):
    t = _only_tournament([game(event, "2026.03.01", "A", "B")])
    assert is_team_event(t, {}) is team


@pytest.mark.parametrize(
    ("event_types", "team"),
    [
        (["team", "team-k.o.", "swiss"], True),
        (["team", "swiss", "swiss"], False),
        ([None, None], False),
    ],
)
def test_team_event_type_majority(event_types: list[str | None], team: bool):
    games = [
        game("Fictional Cup", "2026.03.01", "A", f"B{i}", rnd=str(i), event_type=kind)
        for i, kind in enumerate(event_types)
    ]
    assert is_team_event(_only_tournament(games), {}) is team


def test_team_override_wins_both_ways():
    club = _only_tournament([game("Fictional Club Cup", "2026.03.01", "A", "B")])
    plain = _only_tournament([game("Fictional Open", "2026.03.01", "A", "B")])
    assert is_team_event(club, {club.tournament_id: False}) is False
    assert is_team_event(plain, {plain.tournament_id: True}) is True


def test_max_fed_share():
    feds = {"1": "AAA", "2": "AAA", "3": "BBB", "4": "CCC"}
    assert max_fed_share(["1", "2", "3", "4"], feds) == 0.5
    assert max_fed_share(["9"], feds) is None


def test_build_dataset_aggregates_per_player_and_skips_rapid():
    ids = {"A": "900001", "B": "900002", "C": "900003", "D": "900004"}
    elos = {"A": 2700, "B": 2680, "C": 2660, "D": 2640}
    results = {
        ("A", "B"): "1-0",
        ("A", "C"): "1-0",
        ("A", "D"): "1-0",
        ("B", "C"): "1-0",
        ("B", "D"): "1-0",
        ("C", "D"): "1/2-1/2",
    }
    text = "\n".join(
        pgn(
            "Fictional Invitational",
            "2026.06.01",
            w,
            b,
            r,
            white_elo=elos[w],
            black_elo=elos[b],
            white_id=ids[w],
            black_id=ids[b],
            time_control="90+30",
        )
        for (w, b), r in results.items()
    )
    text += pgn(
        "Fictional Rapid",
        "2026.06.05",
        "A",
        "B",
        white_elo=2700,
        black_elo=2680,
        white_id="900001",
        black_id="900002",
    )
    feds = {"A": "AAA", "B": "AAA", "C": "BBB", "D": "BBB"}
    players = {
        ids[n]: PlayerInfo(name=n, fed=feds[n], title="GM", fide_elo=elos[n])
        for n in ids
    }
    dataset = build_dataset(
        parse_games(text), players, date(2026, 12, 12), "2026-12-12T00:00:00Z"
    )
    records = {r.fide_id: r for r in dataset.performances}
    assert len(dataset.performances) == 4
    assert set(dataset.players) == set(ids.values())
    a, d = records["900001"], records["900004"]
    assert (a.games, a.score, a.avg_opp_rating, a.format) == (3, 3.0, 2660.0, "closed")
    assert (d.games, d.score, d.avg_opp_rating) == (3, 0.5, 2680.0)
    assert a.tar == 2670.0
    assert a.max_fed_share == 0.67
    assert a.team is False
    assert (a.pooled, a.parts) == (1, [])
    assert b'"pooled"' not in msgspec.json.encode(a)
    assert b'"parts"' not in msgspec.json.encode(a)
    assert dataset.window_start == "2023-12-12"


def test_build_dataset_drops_untagged_tournaments_with_many_games_per_day():
    ids = {"A": "900001", "B": "900002", "C": "900003", "D": "900004"}
    text = "\n".join(
        pgn(
            "Fictional Youth Open",
            "2026.06.01",
            "A",
            b,
            rnd=str(i),
            white_id=ids["A"],
            black_id=ids[b],
        )
        for i, b in enumerate("BCD")
    )
    players = {
        pid: PlayerInfo(name=n, fed="XXX", title="GM", fide_elo=2700)
        for n, pid in ids.items()
    }
    dataset = build_dataset(
        parse_games(text), players, date(2026, 12, 12), "2026-12-12T00:00:00Z"
    )
    assert dataset.performances == []


def test_build_dataset_flags_team_events_and_applies_overrides():
    ids = {"A": "900001", "B": "900002"}
    text = pgn(
        "Fictional Club Cup",
        "2026.06.01",
        "A",
        "B",
        white_id=ids["A"],
        black_id=ids["B"],
    )
    players = {
        ids[n]: PlayerInfo(name=n, fed="XXX", title="GM", fide_elo=2700) for n in ids
    }
    games = parse_games(text)
    flagged = build_dataset(games, players, date(2026, 12, 12), "2026-12-12T00:00:00Z")
    assert {r.team for r in flagged.performances} == {True}
    tournament_id = flagged.performances[0].tournament_id
    overrides = Overrides(team={tournament_id: False})
    cleared = build_dataset(
        games, players, date(2026, 12, 12), "2026-12-12T00:00:00Z", overrides
    )
    assert {r.team for r in cleared.performances} == {False}


def _league_text(event: str, rounds: list[tuple[str, str]]) -> str:
    """Player A (900001) plays one 2600-rated opponent per round; (site, date) per round."""
    return "\n".join(
        pgn(
            event,
            day,
            "A",
            f"Opp{i}",
            site=site,
            rnd=str(i + 1),
            white_elo=2700,
            black_elo=2600,
            white_id="900001",
            black_id=str(910000 + i),
            time_control="90+30",
        )
        for i, (site, day) in enumerate(rounds)
    )


def _league_dataset(text: str) -> Dataset:
    players = {"900001": PlayerInfo(name="A", fed="XXX", title="GM", fide_elo=2700)}
    return build_dataset(
        parse_games(text), players, date(2026, 12, 12), "2026-12-12T00:00:00Z"
    )


def test_league_season_over_many_sites_is_one_performance_per_season():
    season_one = [
        ("Berlin", "2026.01.10"),
        ("Berlin", "2026.01.11"),
        ("Munich", "2026.02.10"),
        ("Munich", "2026.02.11"),
        ("Hamburg", "2026.03.10"),
        ("Hamburg", "2026.03.11"),
    ]
    season_two = [("Berlin", "2026.10.10"), ("Munich", "2026.11.10")]
    text = "\n".join(
        [
            _league_text("Fictional Bundesliga 2026", season_one),
            _league_text("Fictional Bundesliga 2026", season_two),
        ]
    )
    records = sorted(_league_dataset(text).performances, key=lambda r: r.end_date)
    assert [(r.games, r.score, r.avg_opp_rating) for r in records] == [
        (6, 6.0, 2600.0),
        (2, 2.0, 2600.0),
    ]
    assert records[0].tournament_id != records[1].tournament_id
    assert all(r.team and r.format == "open" for r in records)
    assert [(r.pooled, r.parts) for r in records] == [(3, []), (2, [])]


FRENCH_STAGES = [
    ("TCh-FRA Top 16 GpA 2026", "Paris", ["2026.01.10", "2026.01.11"]),
    ("TCh-FRA Top 16 GpB 2026", "Lyon", ["2026.02.10", "2026.02.11"]),
    ("TCh-FRA Top 16 Haute 2026", "Nice", ["2026.03.10", "2026.03.11", "2026.03.12"]),
    ("TCh-FRA Top 16 Basse 2026", "Metz", ["2026.04.10", "2026.04.11"]),
]


def _stages_text(stages: list[tuple[str, str, list[str]]]) -> str:
    return "\n".join(
        _league_text(event, [(site, day) for day in days])
        for event, site, days in stages
    )


@pytest.mark.parametrize(
    ("event", "key"),
    [
        ("TCh-FRA Top 16 GpA 2026", "tch fra top 16"),
        ("TCh-FRA Top 16 GpB 2026", "tch fra top 16"),
        ("TCh-FRA Top 16 Haute 2026", "tch fra top 16"),
        ("TCh-FRA Top 16 Basse 2026", "tch fra top 16"),
        ("CHN League Division A Pt1", "chn league division a"),
        ("CHN League Division A Pt2", "chn league division a"),
        ("CHN Div A Relegation", "chn league division a"),
        ("TCh-CHN DivA Finals 2025", "chn league division a"),
        ("TCh-CHN DivA Finals 2024", "chn league division a"),
        ("TCh-CHN DivA Standard", "chn league division a"),
        ("Bundesliga 2025-26", "bundesliga 26"),
        ("Bundesliga 2026-27", "bundesliga 27"),
        ("Final", "final"),
    ],
)
def test_season_key_strips_stage_words(event: str, key: str):
    assert season_key(event) == key


def test_french_league_stages_are_one_performance_with_summed_games():
    (record,) = _league_dataset(_stages_text(FRENCH_STAGES)).performances
    assert (record.games, record.score, record.avg_opp_rating) == (9, 9.0, 2600.0)
    assert record.team
    assert record.event_name == "TCh-FRA Top 16 Haute 2026"
    assert record.tournament_id == "tch-fra-top-16-2026-04"
    assert record.pooled == 4
    assert record.parts == [event for event, _, _ in FRENCH_STAGES]


def test_chinese_league_stages_over_one_season_are_one_performance():
    stages = [
        ("CHN League Division A Pt1", "Shanghai", ["2025.03.10", "2025.03.11"]),
        ("CHN League Division A Pt2", "Wuxi", ["2025.06.19", "2025.06.20"]),
        ("TCh-CHN DivA Finals 2025", "Wuxi", ["2025.08.15", "2025.08.16"]),
        ("CHN Div A Relegation", "Wuxi", ["2025.08.20"]),
    ]
    (record,) = _league_dataset(_stages_text(stages)).performances
    assert (record.games, record.score) == (7, 7.0)
    assert record.team
    assert record.event_name == "CHN League Division A Pt1"
    assert record.pooled == 4
    assert record.parts == [event for event, _, _ in stages]


def test_chinese_seasons_over_120_days_apart_stay_separate():
    stages = [
        ("CHN League Division A Pt1", "Shanghai", ["2024.06.10", "2024.06.11"]),
        ("TCh-CHN DivA Finals 2024", "Wuxi", ["2024.08.10", "2024.08.11"]),
        ("CHN League Division A Pt2", "Shanghai", ["2025.01.20", "2025.01.21"]),
    ]
    first, second = sorted(
        _league_dataset(_stages_text(stages)).performances, key=lambda r: r.end_date
    )
    assert (first.games, first.pooled, len(first.parts)) == (4, 2, 2)
    assert (second.games, second.pooled, second.parts) == (2, 1, [])
    assert first.tournament_id != second.tournament_id


def test_stage_words_do_not_pool_non_team_events():
    tournaments = group_tournaments(
        [
            game("Fictional Open", "2026.03.01", "A", "B"),
            game("Fictional Open Final", "2026.03.01", "C", "D"),
        ]
    )
    assert sorted(t.event_name for t in tournaments) == [
        "Fictional Open",
        "Fictional Open Final",
    ]


def test_global_chess_league_games_are_excluded_from_the_dataset():
    rounds = [("Mumbai", f"2026.06.{day:02d}") for day in range(1, 8)]
    assert _league_dataset(_league_text("TechM GCL 2026", rounds)).performances == []


def test_circuit_points_are_read_per_fide_id() -> None:
    page = Path("tests/fixtures/fide_circuit_snippet.html").read_text(encoding="utf-8")
    points = parse_points(page)
    assert points == {"14205483": 93.89, "5202213": 93.11}
