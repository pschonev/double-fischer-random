import { scorePlayer } from "./scoring";
import type {
  Dataset,
  Params,
  PerformanceRecord,
  PlayerInfo,
  PlayerScore,
  ScoredEvent,
  Status,
} from "./types";

const MINUS = "−";
const HINT_STATUSES: Status[] = [
  "team_event",
  "min_games",
  "open_floor",
  "closed_floor",
];

export type RankedBy = "score" | "elo" | "events" | "opp" | "tpr" | "circuit";

export interface Standing {
  id: string;
  info: PlayerInfo;
  result: PlayerScore;
  scoreRank: number;
  eloRank: number;
  /** Best-first rank among all players in each rated column; absent when the player has no value. */
  ranks: Partial<Record<RankedBy, number>>;
}

const RANK_VALUES: Record<
  RankedBy,
  (info: PlayerInfo, result: PlayerScore) => number | null | undefined
> = {
  score: (_, r) => r.score,
  elo: (i) => i.fide_elo,
  events: (_, r) => r.counted.length,
  opp: (_, r) => r.avgOpposition,
  tpr: (_, r) => r.tpr12m,
  circuit: (i) => i.fide_circuit_points,
};

export function groupByPlayer(
  performances: PerformanceRecord[],
): Map<string, PerformanceRecord[]> {
  const groups = new Map<string, PerformanceRecord[]>();
  for (const perf of performances) {
    const list = groups.get(perf.fide_id);
    if (list) list.push(perf);
    else groups.set(perf.fide_id, [perf]);
  }
  return groups;
}

function ranks(
  ids: string[],
  value: (id: string) => number,
): Map<string, number> {
  const order = [...ids].sort((a, b) => value(b) - value(a));
  return new Map(order.map((id, i) => [id, i + 1]));
}

/** Competition ranks (1, 1, 3), best first; players without a value get none. */
function tiedRanks(
  values: Map<string, number | null | undefined>,
): Map<string, number> {
  const rated = [...values]
    .filter((e): e is [string, number] => e[1] != null)
    .sort((a, b) => b[1] - a[1]);
  const out = new Map<string, number>();
  rated.forEach(([id, v], i) =>
    out.set(
      id,
      i > 0 && v === rated[i - 1][1] ? out.get(rated[i - 1][0])! : i + 1,
    ),
  );
  return out;
}

/** All players scored and ranked, best first. */
export function computeStandings(
  data: Dataset,
  byPlayer: Map<string, PerformanceRecord[]>,
  params: Params,
): Standing[] {
  const ids = Object.keys(data.players);
  const results = new Map(
    ids.map((id) => [
      id,
      scorePlayer(byPlayer.get(id) ?? [], data.window_end, params),
    ]),
  );
  const scoreRank = ranks(ids, (id) => results.get(id)!.score);
  const eloRank = ranks(ids, (id) => data.players[id].fide_elo);
  const columnRanks = Object.entries(RANK_VALUES).map(
    ([key, value]) =>
      [
        key as RankedBy,
        tiedRanks(
          new Map(
            ids.map((id) => [id, value(data.players[id], results.get(id)!)]),
          ),
        ),
      ] as const,
  );
  return ids
    .map((id) => ({
      id,
      info: data.players[id],
      result: results.get(id)!,
      scoreRank: scoreRank.get(id)!,
      eloRank: eloRank.get(id)!,
      ranks: Object.fromEntries(
        columnRanks.flatMap(([key, r]) =>
          r.has(id) ? [[key, r.get(id)!]] : [],
        ),
      ),
    }))
    .sort((a, b) => a.scoreRank - b.scoreRank);
}

export function weightLabel(weight: number): string {
  if (weight >= 1) return "100%";
  if (weight <= 0) return "0%";
  return `${Math.round(weight * 100)}% (tail)`;
}

export function pooledLabel(perf: PerformanceRecord): string | null {
  const n = perf.pooled ?? 1;
  return n > 1 ? `pooled from ${n} events` : null;
}

function belowFloor(kind: string, floor: number, field: number): string {
  return `${kind} floor ${floor} — field ${field.toFixed(1)} (${MINUS}${(floor - field).toFixed(1)})`;
}

/** Why an event is not counted, with the actual numbers; "" for a counted event. */
export function eventReason(e: ScoredEvent, params: Params): string {
  const { perf } = e;
  switch (e.status) {
    case "counted":
      return "";
    case "outside_window":
      return `Outside window (ended ${perf.end_date})`;
    case "team_event":
      return "Team events excluded";
    case "min_games":
      return `${perf.games} of ${params.minGames} games`;
    case "open_floor":
      return belowFloor("Open", params.openFloor, perf.avg_opp_rating);
    case "closed_floor":
      return belowFloor("Closed", params.closedFloor, perf.avg_opp_rating);
    case "old_cap":
    case "below_top_k":
      return reasonLabel(e.status, params);
  }
}

export interface EventGroups {
  counted: ScoredEvent[];
  belowTopK: ScoredEvent[];
  ineligible: ScoredEvent[];
  outside: ScoredEvent[];
}

const newestFirst = (a: ScoredEvent, b: ScoredEvent): number =>
  b.perf.end_date.localeCompare(a.perf.end_date);

export function groupEvents(result: PlayerScore): EventGroups {
  const dropped = (...statuses: Status[]) =>
    result.dropped.filter((e) => statuses.includes(e.status)).sort(newestFirst);
  return {
    counted: [...result.counted].sort(newestFirst),
    belowTopK: dropped("below_top_k", "old_cap"),
    ineligible: dropped(
      "team_event",
      "min_games",
      "open_floor",
      "closed_floor",
    ),
    outside: dropped("outside_window"),
  };
}

export interface MissedHint {
  text: string;
  title: string;
}

/** Main reasons for empty slots among in-window dropped events; null when all slots are filled. */
export function missedHint(
  result: PlayerScore,
  params: Params,
): MissedHint | null {
  if (result.baselineSlots === 0) return null;
  const counts = new Map<Status, number>();
  for (const e of result.dropped) {
    if (HINT_STATUSES.includes(e.status))
      counts.set(e.status, (counts.get(e.status) ?? 0) + 1);
  }
  const ranked = [...counts].sort((a, b) => b[1] - a[1]);
  const parts = ranked.map(
    ([status, n]) => `${n}× ${reasonLabel(status, params)}`,
  );
  const slots = `${result.baselineSlots} empty ${result.baselineSlots === 1 ? "slot" : "slots"}`;
  if (parts.length === 0)
    return {
      text: "few events",
      title: `${slots}: no ineligible events in the window`,
    };
  return { text: parts[0], title: `${slots}: ${parts.join(", ")}` };
}

export function reasonLabel(status: Status, params: Params): string {
  switch (status) {
    case "counted":
      return "Counted";
    case "below_top_k":
      return `Below Top ${params.k}`;
    case "old_cap":
      return `Old-event cap (${params.maxOld})`;
    case "outside_window":
      return "Outside window";
    case "team_event":
      return "Team event";
    case "min_games":
      return `< ${params.minGames} games`;
    case "open_floor":
      return `Open < ${params.openFloor}`;
    case "closed_floor":
      return `Closed < ${params.closedFloor}`;
  }
}
