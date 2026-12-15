"""Header-only PGN parsing, classical filter, grouping and format/team heuristics."""

import re
import unicodedata
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import date

from candidates.models import Format

TAG = re.compile(r'^\[(\w+)\s+"(.*)"\]\s*$')
FAST_EVENT = re.compile(
    r"\brapid\b|\brap\b|blitz|(?-i:\bBl\b)|armageddon|tie-?break|\btb\b|bullet"
    r"|(?<!\d)960(?!\d)|freestyle|fischer ?random|fast classical|9lx|\bclutch\b"
    r"|\be-?sports|speed ?chess|titled tue|\bonline\b|\bgcl\b|global chess league",
    re.IGNORECASE,
)
ONLINE_SITE = re.compile(r"\bINT\b|(?i:chess\.com|lichess|online)")
TEAM_EVENT = re.compile(
    r"olympiad|bundesliga|\bleague\b|\bliga\b|\bteams?\b|club cup|4ncl|\btch-",
    re.IGNORECASE,
)
MOVES_PREFIX = re.compile(r"^\s*\d+\s*/")
FIRST_INT = re.compile(r"\d+")
MINUTES_MARKER = re.compile(r"min|\d\s*m\b|'|^\s*G/", re.IGNORECASE)
YEAR_OR_ORDINAL = re.compile(r"\b(\d{4}|\d+(st|nd|rd|th))\b")
NON_ALNUM = re.compile(r"[^a-z0-9]+")
STAGE_WORDS = re.compile(
    r"\b(?:(?:pt|part|stage) ?\d*|(?:gp|group) ?[ab]|haute|basse|finals?"
    r"|relegation|play ?offs?|standard)\b",
)
SEASON_ALIASES = {
    "chn div a": "chn league division a",
    "tch chn diva": "chn league division a",
}
RESULTS = {"1-0": 1.0, "0-1": 0.0, "1/2-1/2": 0.5, "½-½": 0.5}
DATE_PARTS = 3
CLASSICAL_MIN_MINUTES = 60
MIN_SECONDS_VALUE = 180
MAX_GAMES_PER_PLAYER_DAY = 2
MAX_GAP_DAYS = 10
TEAM_SEASON_GAP_DAYS = 120
SUB_EVENT_MAX_GAP_DAYS = 4
SUB_EVENT_MIN_CONTAINMENT = 0.75
OPEN_MIN_PLAYERS = 30
CLOSED_MAX_PLAYERS = 16
ROUND_ROBIN_MIN_RATIO = 0.75
CLOSED_MARKERS = (
    "masters",
    "superbet",
    "sinquefield",
    "norway chess",
    "candidates",
    "wijk aan zee",
    "tata steel",
)


@dataclass(frozen=True)
class Game:
    event: str
    site: str
    day: date
    round_no: str
    white: str
    black: str
    white_score: float
    white_elo: int | None
    black_elo: int | None
    white_id: str | None
    black_id: str | None
    time_control: str | None
    event_type: str | None


@dataclass(frozen=True)
class Tournament:
    tournament_id: str
    event_name: str
    site: str
    end_date: date
    games: tuple[Game, ...]


def split_headers(text: str) -> list[dict[str, str]]:
    """Header tags of every game; move text is skipped, a repeated Event starts a game."""
    games: list[dict[str, str]] = []
    current: dict[str, str] = {}
    for line in text.splitlines():
        match = TAG.match(line.strip())
        if match is None:
            continue
        name, value = match.groups()
        if name == "Event" and "Event" in current:
            games.append(current)
            current = {}
        current[name] = value
    if current:
        games.append(current)
    return games


def _positive_int(value: str | None) -> int | None:
    return int(value) if value is not None and value.isdigit() and int(value) else None


def _parse_day(value: str) -> date | None:
    parts = value.split(".")
    if len(parts) != DATE_PARTS or not all(p.isdigit() for p in parts):
        return None
    try:
        return date(int(parts[0]), int(parts[1]), int(parts[2]))
    except ValueError:
        return None


def to_game(tags: Mapping[str, str]) -> Game | None:
    """A Game from header tags, or None when date, players or result are unusable."""
    day = _parse_day(tags.get("Date", ""))
    result = RESULTS.get(tags.get("Result", ""))
    if day is None or result is None or "White" not in tags or "Black" not in tags:
        return None
    white_id = _positive_int(tags.get("WhiteFideId"))
    black_id = _positive_int(tags.get("BlackFideId"))
    return Game(
        event=tags.get("Event", ""),
        site=tags.get("Site", ""),
        day=day,
        round_no=tags.get("Round", ""),
        white=tags["White"],
        black=tags["Black"],
        white_score=result,
        white_elo=_positive_int(tags.get("WhiteElo")),
        black_elo=_positive_int(tags.get("BlackElo")),
        white_id=None if white_id is None else str(white_id),
        black_id=None if black_id is None else str(black_id),
        time_control=tags.get("TimeControl"),
        event_type=tags.get("EventType"),
    )


def parse_games(text: str) -> list[Game]:
    """Header-only parse of PGN text into unique games."""
    games = (to_game(tags) for tags in split_headers(text))
    unique = {
        (g.event, g.site, g.day, g.round_no, g.white, g.black): g
        for g in games
        if g is not None
    }
    return list(unique.values())


def base_minutes(time_control: str) -> float | None:
    """Base minutes of the first stage of a messy TimeControl tag, None if unparsable."""
    stage = next((s for s in time_control.split(":") if FIRST_INT.search(s)), None)
    if stage is None:
        return None
    first_int = FIRST_INT.search(MOVES_PREFIX.sub("", stage))
    if first_int is None:
        return None
    number = int(first_int[0])
    if MINUTES_MARKER.search(time_control) or number < MIN_SECONDS_VALUE:
        return float(number)
    return number / 60


def is_excluded_game(game: Game) -> bool:
    """True for fast, freestyle/960, esports and online games by event name or site."""
    return (
        FAST_EVENT.search(game.event) is not None
        or ONLINE_SITE.search(game.site) is not None
    )


def _max_games_per_player_day(tournament: Tournament) -> int:
    counts: Counter[tuple[str, date]] = Counter()
    for g in tournament.games:
        counts[g.white_id or g.white, g.day] += 1
        counts[g.black_id or g.black, g.day] += 1
    return max(counts.values())


def is_classical_tournament(tournament: Tournament) -> bool:
    """Majority base time >= 60 min if TimeControl is known, else <= 2 games per player-day."""
    parsed = [
        base_minutes(g.time_control)
        for g in tournament.games
        if g.time_control is not None
    ]
    minutes = [m for m in parsed if m is not None]
    if 2 * len(minutes) > len(tournament.games):
        slow = sum(m >= CLASSICAL_MIN_MINUTES for m in minutes)
        return 2 * slow > len(minutes)
    return _max_games_per_player_day(tournament) <= MAX_GAMES_PER_PLAYER_DAY


def normalize_event(name: str) -> str:
    """Lowercase ASCII event name without years and ordinals."""
    ascii_name = (
        unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode().lower()
    )
    return NON_ALNUM.sub(" ", YEAR_OR_ORDINAL.sub(" ", ascii_name)).strip()


def season_key(event_name: str) -> str:
    """Normalized league name without stage words, shared by all stages of a season."""
    name = normalize_event(event_name)
    stripped = " ".join(STAGE_WORDS.sub(" ", name).split())
    if not stripped:
        return name
    return SEASON_ALIASES.get(stripped, stripped)


def _clusters(games: Sequence[Game], max_gap_days: int) -> list[list[Game]]:
    """Split date-sorted games where consecutive game dates are over max_gap_days apart."""
    clusters: list[list[Game]] = []
    for game in sorted(games, key=lambda g: g.day):
        if clusters and (game.day - clusters[-1][-1].day).days <= max_gap_days:
            clusters[-1].append(game)
        else:
            clusters.append([game])
    return clusters


def _slug(*keys: str) -> str:
    return "-".join(key.replace(" ", "-") for key in keys)


def _tournaments(
    groups: Mapping[tuple[str, ...], Sequence[Game]], max_gap_days: int,
) -> list[Tournament]:
    tournaments: list[Tournament] = []
    for keys, members in groups.items():
        for cluster in _clusters(members, max_gap_days):
            end = cluster[-1].day
            tournaments.append(
                Tournament(
                    f"{_slug(*keys)}-{end:%Y-%m}",
                    cluster[0].event,
                    cluster[0].site,
                    end,
                    tuple(cluster),
                ),
            )
    return tournaments


def _named_after_main_stage(season: Tournament) -> Tournament:
    """Named after the stage with the most games (earliest on ties), team-named stages first."""
    names = Counter(g.event for g in season.games)
    team_names = Counter({n: c for n, c in names.items() if TEAM_EVENT.search(n)})
    name = (team_names or names).most_common(1)[0][0]
    return replace(season, event_name=name)


def _pool_team_seasons(tournaments: Sequence[Tournament]) -> list[Tournament]:
    """Merge team tournaments of one league (stages and sites ignored) into seasons."""
    groups: dict[tuple[str, ...], list[Game]] = defaultdict(list)
    for t in tournaments:
        groups[(season_key(t.event_name),)].extend(t.games)
    seasons = _tournaments(groups, TEAM_SEASON_GAP_DAYS)
    return [_named_after_main_stage(s) for s in seasons]


def source_events(tournament: Tournament) -> list[list[Game]]:
    """The (event, site, date-cluster) tournaments pooled or merged into this one, by start."""
    groups: dict[tuple[str, ...], list[Game]] = defaultdict(list)
    for g in tournament.games:
        groups[normalize_event(g.event), normalize_event(g.site)].append(g)
    clusters = [c for members in groups.values() for c in _clusters(members, MAX_GAP_DAYS)]
    return sorted(clusters, key=lambda c: c[0].day)


def _start_date(tournament: Tournament) -> date:
    return min(g.day for g in tournament.games)


def _is_sub_event(small: Tournament, large: Tournament) -> bool:
    """Close in time and mostly the same players as the larger tournament."""
    gap = max(_start_date(small), _start_date(large)) - min(
        small.end_date, large.end_date,
    )
    if gap.days > SUB_EVENT_MAX_GAP_DAYS:
        return False
    players = tournament_players(small)
    shared = len(players & tournament_players(large))
    return shared >= SUB_EVENT_MIN_CONTAINMENT * len(players)


def _merge_sub_events(tournaments: Sequence[Tournament]) -> list[Tournament]:
    """Fold split sub-events (e.g. a final stage) into the larger tournament of a site."""
    by_site: dict[str, list[Tournament]] = defaultdict(list)
    for t in tournaments:
        by_site[normalize_event(t.site)].append(t)
    merged: list[Tournament] = []
    for site_key, site_tournaments in by_site.items():
        if not site_key:
            merged.extend(site_tournaments)
            continue
        hosts: list[Tournament] = []
        for t in sorted(
            site_tournaments, key=lambda x: len(tournament_players(x)), reverse=True,
        ):
            index = next((i for i, h in enumerate(hosts) if _is_sub_event(t, h)), None)
            if index is None:
                hosts.append(t)
                continue
            host = hosts[index]
            hosts[index] = Tournament(
                host.tournament_id,
                host.event_name,
                host.site,
                max(host.end_date, t.end_date),
                host.games + t.games,
            )
        merged.extend(hosts)
    return merged


def group_tournaments(games: Sequence[Game]) -> list[Tournament]:
    """Group by event name and site (team seasons by name only); merge split sub-events."""
    groups: dict[tuple[str, ...], list[Game]] = defaultdict(list)
    for game in games:
        groups[normalize_event(game.event), normalize_event(game.site)].append(game)
    local = _tournaments(groups, MAX_GAP_DAYS)
    flagged = [t for t in local if is_team_event(t, {})]
    league_keys = {season_key(t.event_name) for t in flagged}
    teams = [t for t in local if season_key(t.event_name) in league_keys]
    others = [t for t in local if season_key(t.event_name) not in league_keys]
    tournaments = _pool_team_seasons(teams) + _merge_sub_events(others)
    return sorted(tournaments, key=lambda t: (t.end_date, t.tournament_id))


def tournament_players(tournament: Tournament) -> set[str]:
    """Distinct players keyed by FIDE id, or by name when the id is missing."""
    keys = {g.white_id or g.white for g in tournament.games}
    return keys | {g.black_id or g.black for g in tournament.games}


def classify_format(tournament: Tournament, overrides: Mapping[str, Format]) -> Format:
    """Open or closed: override first, then size, name markers, round-robin shape."""
    if tournament.tournament_id in overrides:
        return overrides[tournament.tournament_id]
    n_players = len(tournament_players(tournament))
    if n_players >= OPEN_MIN_PLAYERS:
        return "open"
    name = normalize_event(tournament.event_name)
    if any(marker in name for marker in CLOSED_MARKERS):
        return "closed"
    games_per_player = 2 * len(tournament.games) / n_players
    round_robin_ratio = games_per_player / max(1, n_players - 1)
    if n_players <= CLOSED_MAX_PLAYERS and round_robin_ratio >= ROUND_ROBIN_MIN_RATIO:
        return "closed"
    return "open"


def is_team_event(tournament: Tournament, overrides: Mapping[str, bool]) -> bool:
    """Team competition by name or majority EventType "team*"; override first."""
    if tournament.tournament_id in overrides:
        return overrides[tournament.tournament_id]
    if TEAM_EVENT.search(tournament.event_name) is not None:
        return True
    team_games = sum(
        g.event_type is not None and g.event_type.lower().startswith("team")
        for g in tournament.games
    )
    return 2 * team_games > len(tournament.games)


def max_fed_share(
    opponent_ids: Sequence[str], fed_of: Mapping[str, str],
) -> float | None:
    """Largest share of opponents from one federation among those with a known one."""
    feds = [fed_of[o] for o in opponent_ids if o in fed_of]
    if not feds:
        return None
    return max(Counter(feds).values()) / len(feds)
