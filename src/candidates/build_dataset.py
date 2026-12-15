"""Turn parsed games and player metadata into the performances.json contract."""

import logging
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import msgspec
from cyclopts import App

from candidates.models import (
    Dataset,
    Format,
    Overrides,
    PerformanceRecord,
    PlayerInfo,
)
from candidates.parse_pgn import (
    Game,
    Tournament,
    classify_format,
    group_tournaments,
    is_classical_tournament,
    is_excluded_game,
    is_team_event,
    max_fed_share,
    parse_games,
    source_events,
)

logger = logging.getLogger(__name__)

DATA_DAYS = 1096
MIN_PLAYER_ELO = 2600
OUTPUT_PATH = Path("web/public/candidates/performances.json")
OVERRIDES_PATH = Path("data/candidates/event_overrides.json")


@dataclass(frozen=True)
class Result:
    """One game from a single player's point of view."""

    player_id: str
    opponent_id: str | None
    opponent_elo: int | None
    score: float


def results_of(game: Game) -> list[Result]:
    """The game as a result for each side that carries a FIDE id."""
    sides = [
        (game.white_id, game.black_id, game.black_elo, game.white_score),
        (game.black_id, game.white_id, game.white_elo, 1.0 - game.white_score),
    ]
    return [
        Result(me, opp, opp_elo, score)
        for me, opp, opp_elo, score in sides
        if me is not None
    ]


def field_rating(tournament: Tournament) -> float | None:
    """Mean header Elo of the distinct players (TAR), None if no Elo is known."""
    elos: dict[str, int] = {}
    for g in tournament.games:
        sides = (
            (g.white_id or g.white, g.white_elo),
            (g.black_id or g.black, g.black_elo),
        )
        elos.update({key: elo for key, elo in sides if elo is not None})
    return sum(elos.values()) / len(elos) if elos else None


def _rounded(value: float | None, digits: int) -> float | None:
    return None if value is None else round(value, digits)


def pooling(
    sources: Sequence[tuple[str, set[str | None]]], player_id: str,
) -> tuple[int, list[str]]:
    """Source events the player played in, and their distinct names if more than one."""
    names = [name for name, ids in sources if player_id in ids]
    distinct = list(dict.fromkeys(names))
    return len(names), distinct if len(distinct) > 1 else []


def performance_records(
    tournament: Tournament,
    fmt: Format,
    players: Mapping[str, PlayerInfo],
    fed_of: Mapping[str, str],
    *,
    team: bool,
) -> list[PerformanceRecord]:
    """One record per tracked player; games against unrated opponents are skipped."""
    by_player: dict[str, list[Result]] = defaultdict(list)
    for game in tournament.games:
        for result in results_of(game):
            if result.player_id in players:
                by_player[result.player_id].append(result)
    tar = _rounded(field_rating(tournament), 1)
    sources = [
        (cluster[0].event, {i for g in cluster for i in (g.white_id, g.black_id)})
        for cluster in source_events(tournament)
    ]
    records = []
    for player_id, results in by_player.items():
        rated = [r for r in results if r.opponent_elo is not None]
        if not rated:
            continue
        opponents = [r.opponent_id for r in rated if r.opponent_id is not None]
        mean_opp = sum(r.opponent_elo or 0 for r in rated) / len(rated)
        pooled, parts = pooling(sources, player_id)
        records.append(
            PerformanceRecord(
                fide_id=player_id,
                tournament_id=tournament.tournament_id,
                event_name=tournament.event_name,
                end_date=tournament.end_date.isoformat(),
                format=fmt,
                games=len(rated),
                score=sum(r.score for r in rated),
                avg_opp_rating=round(mean_opp, 1),
                tar=tar,
                max_fed_share=_rounded(max_fed_share(opponents, fed_of), 2),
                team=team,
                pooled=pooled,
                parts=parts,
            ),
        )
    return records


def build_dataset(
    games: Sequence[Game],
    players: Mapping[str, PlayerInfo],
    window_end: date,
    generated_at: str,
    overrides: Overrides | None = None,
    min_elo: int = MIN_PLAYER_ELO,
) -> Dataset:
    """Classical tournaments up to 36 months back, per player.

    36 months covers the widest window (24) plus tail (12) the UI sliders allow.
    """
    manual = overrides or Overrides()
    window_start = window_end - timedelta(days=DATA_DAYS)
    tracked = {pid: info for pid, info in players.items() if info.fide_elo >= min_elo}
    fed_of = {pid: info.fed for pid, info in players.items()}
    in_window = [
        g
        for g in games
        if window_start <= g.day <= window_end and not is_excluded_game(g)
    ]
    records: list[PerformanceRecord] = []
    for tournament in group_tournaments(in_window):
        if not is_classical_tournament(tournament):
            continue
        fmt = classify_format(tournament, manual.formats)
        team = is_team_event(tournament, manual.team)
        records.extend(performance_records(tournament, fmt, tracked, fed_of, team=team))
    seen = {r.fide_id for r in records}
    return Dataset(
        generated_at=generated_at,
        window_start=window_start.isoformat(),
        window_end=window_end.isoformat(),
        players={pid: info for pid, info in tracked.items() if pid in seen},
        performances=sorted(
            records, key=lambda r: (r.fide_id, r.end_date, r.tournament_id),
        ),
    )


def load_overrides(path: Path) -> Overrides:
    """Manual overrides ({"formats": {...}, "team": {...}}); a missing file means none."""
    if not path.exists():
        return Overrides()
    return msgspec.json.decode(path.read_bytes(), type=Overrides)


def write_dataset(dataset: Dataset, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    encoded = msgspec.json.format(msgspec.json.encode(dataset), indent=1)
    path.write_bytes(encoded + b"\n")


def circuit_points(year: int | None) -> dict[str, float]:
    """Circuit points by FIDE id from the cached leaderboard; empty if none is cached."""
    from candidates.ingest_circuit import circuit_path, read_points

    path = circuit_path(year or datetime.now(UTC).year)
    if not path.exists():
        logger.warning("No FIDE Circuit leaderboard cached at %s", path)
        return {}
    points = read_points(path)
    logger.info("FIDE Circuit: %d players with points", len(points))
    return points


def build(
    window_end: date | None = None,
    output: Path = OUTPUT_PATH,
    overrides: Path = OVERRIDES_PATH,
    min_elo: int = MIN_PLAYER_ELO,
    circuit_year: int | None = None,
) -> None:
    """Build performances.json from the cached TWIC issues, FIDE list and FIDE Circuit."""
    from candidates.cache import load_manifest
    from candidates.ingest_fide import list_path, read_players
    from candidates.ingest_twic import cached_pgn_texts

    manifest = load_manifest()
    if manifest.fide_list is None:
        raise ValueError("no FIDE list cached; run candidates.ingest_fide first")
    fide = read_players(list_path(manifest.fide_list))
    circuit = circuit_points(circuit_year)
    players = {
        pid: PlayerInfo(
            name=p.name,
            fed=p.fed,
            title=p.title,
            fide_elo=p.rating,
            fide_circuit_points=circuit.get(pid),
        )
        for pid, p in fide.items()
    }
    games = parse_games("\n\n".join(cached_pgn_texts()))
    logger.info("Parsed %d games, %d FIDE players", len(games), len(players))
    now = datetime.now(UTC)
    dataset = build_dataset(
        games,
        players,
        window_end or now.date(),
        now.strftime("%Y-%m-%dT%H:%M:%SZ"),
        load_overrides(overrides),
        min_elo,
    )
    write_dataset(dataset, output)
    logger.info(
        "Wrote %d performances for %d players to %s",
        len(dataset.performances),
        len(dataset.players),
        output,
    )


app = App(name="candidates-build")
app.default(build)

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    app()
