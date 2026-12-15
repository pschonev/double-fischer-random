import { scorePlayer } from "./scoring";
import type { Dataset, Params, PerformanceRecord, PlayerInfo, PlayerScore, ScoredEvent, Status } from "./types";

const MINUS = "−";
const HINT_STATUSES: Status[] = ["team_event","min_games", "open_floor", "closed_floor"];

export interface Standing {
  id: string;
  info: PlayerInfo;
  result: PlayerScore;
  scoreRank: number;
  eloRank: number;
  /** Elo rank minus score rank: positive means the model ranks the player above their Elo position. */
  delta: number;
}

export function groupByPlayer(performances: PerformanceRecord[]): Map<string, PerformanceRecord[]> {
  const groups = new Map<string, PerformanceRecord[]>();
  for (const perf of performances) {
    const list = groups.get(perf.fide_id);
    if (list) list.push(perf);
    else groups.set(perf.fide_id, [perf]);
  }
  return groups;
}

function ranks(ids: string[], value: (id: string) => number): Map<string, number> {
  const order = [...ids].sort((a, b) => value(b) - value(a));
  return new Map(order.map((id, i) => [id, i + 1]));
}

/** All players scored and ranked, best first. */
export function computeStandings(data: Dataset, byPlayer: Map<string, PerformanceRecord[]>, params: Params): Standing[] {
  const ids = Object.keys(data.players);
  const results = new Map(ids.map((id) => [id, scorePlayer(byPlayer.get(id) ?? [], data.window_end, params)]));
  const scoreRank = ranks(ids, (id) => results.get(id)!.score);
  const eloRank = ranks(ids, (id) => data.players[id].fide_elo);
  return ids
    .map((id) => ({
      id,
      info: data.players[id],
      result: results.get(id)!,
      scoreRank: scoreRank.get(id)!,
      eloRank: eloRank.get(id)!,
      delta: eloRank.get(id)! - scoreRank.get(id)!,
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

const newestFirst = (a: ScoredEvent, b: ScoredEvent): number => b.perf.end_date.localeCompare(a.perf.end_date);

export function groupEvents(result: PlayerScore): EventGroups {
  const dropped = (...statuses: Status[]) => result.dropped.filter((e) => statuses.includes(e.status)).sort(newestFirst);
  return {
    counted: [...result.counted].sort(newestFirst),
    belowTopK: dropped("below_top_k", "old_cap"),
    ineligible: dropped("team_event", "min_games", "open_floor", "closed_floor"),
    outside: dropped("outside_window"),
  };
}

export interface MissedHint {
  text: string;
  title: string;
}

/** Main reasons for empty slots among in-window dropped events; null when all slots are filled. */
export function missedHint(result: PlayerScore, params: Params): MissedHint | null {
  if (result.baselineSlots === 0) return null;
  const counts = new Map<Status, number>();
  for (const e of result.dropped) {
    if (HINT_STATUSES.includes(e.status)) counts.set(e.status, (counts.get(e.status) ?? 0) + 1);
  }
  const ranked = [...counts].sort((a, b) => b[1] - a[1]);
  const parts = ranked.map(([status, n]) => `${n}× ${reasonLabel(status, params)}`);
  const slots = `${result.baselineSlots} empty ${result.baselineSlots === 1 ? "slot" : "slots"}`;
  if (parts.length === 0) return { text: "few events", title: `${slots}: no ineligible events in the window` };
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
