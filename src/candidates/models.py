"""Contract structs (msgspec, untrusted boundary) and frozen domain dataclasses."""

from dataclasses import dataclass
from datetime import date
from typing import Literal

import msgspec

NO_OLD_CAP = 10

Format = Literal["open", "closed"]
Status = Literal[
    "counted",
    "below_top_k",
    "old_cap",
    "outside_window",
    "team_event",
    "min_games",
    "open_floor",
    "closed_floor",
]


class PlayerInfo(msgspec.Struct, frozen=True):
    """Player metadata as stored in performances.json."""

    name: str
    fed: str
    title: str
    fide_elo: int
    fide_circuit_points: float | None = None


class PerformanceRecord(msgspec.Struct, frozen=True, omit_defaults=True):
    """One player's raw result in one tournament, as stored in performances.json."""

    fide_id: str
    tournament_id: str
    event_name: str
    end_date: str
    format: Format
    games: int
    score: float
    avg_opp_rating: float
    tar: float | None = None
    max_fed_share: float | None = None
    team: bool = False
    pooled: int = 1
    parts: list[str] = []


class Dataset(msgspec.Struct, frozen=True):
    """The performances.json contract."""

    generated_at: str
    window_start: str
    window_end: str
    players: dict[str, PlayerInfo]
    performances: list[PerformanceRecord]
    fixture: bool = False


class Overrides(msgspec.Struct, frozen=True):
    """Manual per-tournament corrections to the format and team heuristics."""

    formats: dict[str, Format] = msgspec.field(default_factory=dict)
    team: dict[str, bool] = msgspec.field(default_factory=dict)


@dataclass(frozen=True)
class Performance:
    tournament_id: str
    event_name: str
    end_date: date
    format: Format
    games: int
    score: float
    avg_opp_rating: float
    tar: float | None
    max_fed_share: float | None
    team: bool = False


@dataclass(frozen=True)
class Params:
    window_months: float = 12.0
    tail_months: float = 6.0
    k: int = 5
    d: float = 2.0
    anchor: float = 2600.0
    max_old: int = NO_OLD_CAP
    min_open: int = 1
    open_floor: float = 2500.0
    closed_floor: float = 2650.0
    alpha: float = 0.0
    min_games: int = 7
    baseline: float = 2500.0
    include_team: bool = True


@dataclass(frozen=True)
class ScoredEvent:
    perf: Performance
    weight: float
    old: bool
    atpr: float
    rating: float
    raw_tpr: float
    status: Status


@dataclass(frozen=True)
class PlayerScore:
    score: float
    counted: tuple[ScoredEvent, ...]
    dropped: tuple[ScoredEvent, ...]
    baseline_slots: int
    avg_opposition: float | None
    tpr_12m: float | None


def to_performance(record: PerformanceRecord) -> Performance:
    """Convert a contract record into the domain type."""
    return Performance(
        tournament_id=record.tournament_id,
        event_name=record.event_name,
        end_date=date.fromisoformat(record.end_date),
        format=record.format,
        games=record.games,
        score=record.score,
        avg_opp_rating=record.avg_opp_rating,
        tar=record.tar,
        max_fed_share=record.max_fed_share,
        team=record.team,
    )
