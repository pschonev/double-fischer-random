// Exact mirror of src/candidates/scoring.py; web/scripts/check-candidates.ts pins both to tests/fixtures/candidates_parity.json.
// Imports use explicit .ts extensions and `import type` so node --experimental-strip-types can run this file.
import type { Params, PerformanceRecord, PlayerScore, ScoredEvent, Status } from "./types.ts";

const P_MIN = 0.01;
const P_MAX = 0.99;
const TAR_FLOOR = 2650;
const OLD_DAYS = 365;
const TPR_MIN_GAMES = 9;
const DAYS_PER_MONTH = 30.4375;
const MS_PER_DAY = 86_400_000;

export const MAX_OLD_OFF = 10;

export const DEFAULT_PARAMS: Params = {
  windowMonths: 12,
  tailMonths: 6,
  k: 5,
  d: 2,
  anchor: 2600,
  maxOld: MAX_OLD_OFF,
  minOpen: 1,
  openFloor: 2500,
  closedFloor: 2650,
  alpha: 0,
  minGames: 7,
  baseline: 2500,
  includeTeam: true,
};

type Combo = [number, number, number, number];

/** Slot classes in fixed order: old open, old closed, recent open, recent closed. */
const CLASSES: [boolean, "open" | "closed"][] = [
  [true, "open"],
  [true, "closed"],
  [false, "open"],
  [false, "closed"],
];

function dayNumber(iso: string): number {
  const [year, month, day] = iso.slice(0, 10).split("-").map(Number);
  return Date.UTC(year, month - 1, day) / MS_PER_DAY;
}

function ageDays(endDate: string, windowEnd: string): number {
  return dayNumber(windowEnd) - dayNumber(endDate);
}

export function ratingDifference(p: number): number {
  return -400 * Math.log10(1 / p - 1);
}

function clampP(p: number): number {
  return Math.min(P_MAX, Math.max(P_MIN, p));
}

export function rawTpr(perf: PerformanceRecord): number {
  return perf.avg_opp_rating + ratingDifference(clampP(perf.score / perf.games));
}

export function atpr(perf: PerformanceRecord, params: Params): number {
  const nEff = perf.games + params.d;
  let p = (perf.score + 0.5 * params.d) / nEff;
  if (params.d === 0) p = clampP(p);
  const rEff = (perf.games * perf.avg_opp_rating + params.d * params.anchor) / nEff;
  const tar = perf.tar ?? null;
  const bonus = tar === null ? 0 : params.alpha * Math.max(0, tar - TAR_FLOOR);
  return rEff + ratingDifference(p) + bonus;
}

export function weight(age: number, params: Params): number {
  const window = params.windowMonths * DAYS_PER_MONTH;
  const tail = params.tailMonths * DAYS_PER_MONTH;
  if (age < 0) return 0;
  if (age <= window) return 1;
  if (age >= window + tail) return 0;
  return 1 - (age - window) / tail;
}

/** Naive TPR over all games of the last 365 days, floors ignored; null under 9 games. */
export function pooledTpr(performances: PerformanceRecord[], windowEnd: string, params: Params): number | null {
  const recent = performances.filter((p) => {
    const age = ageDays(p.end_date, windowEnd);
    return age >= 0 && age <= OLD_DAYS && (params.includeTeam || !p.team);
  });
  const games = recent.reduce((sum, p) => sum + p.games, 0);
  if (games < TPR_MIN_GAMES) return null;
  const meanOpp = recent.reduce((sum, p) => sum + p.games * p.avg_opp_rating, 0) / games;
  const score = recent.reduce((sum, p) => sum + p.score, 0);
  return meanOpp + ratingDifference(clampP(score / games));
}

function ineligibleReason(perf: PerformanceRecord, params: Params): Status | null {
  if (perf.team && !params.includeTeam) return "team_event";
  if (perf.games < params.minGames) return "min_games";
  if (perf.format === "open" && perf.avg_opp_rating < params.openFloor) return "open_floor";
  if (perf.format === "closed" && perf.avg_opp_rating < params.closedFloor) return "closed_floor";
  return null;
}

export function scoreEvent(perf: PerformanceRecord, windowEnd: string, params: Params): ScoredEvent {
  const age = ageDays(perf.end_date, windowEnd);
  const w = weight(age, params);
  const full = atpr(perf, params);
  const status: Status = w === 0 ? "outside_window" : (ineligibleReason(perf, params) ?? "counted");
  return {
    perf,
    weight: w,
    old: age > OLD_DAYS,
    atpr: full,
    rating: params.anchor + w * (full - params.anchor),
    rawTpr: rawTpr(perf),
    status,
  };
}

function ranked(events: ScoredEvent[]): ScoredEvent[] {
  return [...events].sort((a, b) => b.rating - a.rating);
}

function bestCombo(sizes: number[], prefixes: number[][], cap: number, n: number, needOpen: number): Combo | null {
  const [oldOpen, oldClosed, newOpen, newClosed] = sizes;
  let best: Combo | null = null;
  let bestTotal = 0;
  for (let a = 0; a <= Math.min(cap, oldOpen); a++) {
    for (let b = 0; b <= Math.min(cap - a, oldClosed); b++) {
      for (let c = 0; c <= newOpen; c++) {
        const e = n - a - b - c;
        if (e < 0 || e > newClosed || a + c < needOpen) continue;
        const total = prefixes[0][a] + prefixes[1][b] + prefixes[2][c] + prefixes[3][e];
        if (best === null || total > bestTotal) {
          best = [a, b, c, e];
          bestTotal = total;
        }
      }
    }
  }
  return best;
}

export function selectSlots(eligible: ScoredEvent[], params: Params): ScoredEvent[] {
  const classes = CLASSES.map(([old, format]) =>
    ranked(eligible.filter((e) => e.old === old && e.perf.format === format)),
  );
  const sizes = classes.map((c) => c.length);
  const prefixes = classes.map((c) => {
    const sums = [0];
    for (const e of c) sums.push(sums[sums.length - 1] + e.rating);
    return sums;
  });
  const cap = params.maxOld;
  const required = Math.min(params.minOpen, params.k);
  const openReachable = sizes[2] + Math.min(sizes[0], cap);
  const missing = Math.max(0, required - openReachable);
  const selectable = sizes[2] + sizes[3] + Math.min(sizes[0] + sizes[1], cap);
  const n = Math.min(params.k - missing, selectable);
  const best = bestCombo(sizes, prefixes, cap, n, required - missing);
  if (best === null) throw new Error("no feasible slot combination");
  return classes.flatMap((cls, i) => cls.slice(0, best[i]));
}

function droppedStatus(event: ScoredEvent, oldChosen: number, params: Params): Status {
  if (event.status !== "counted") return event.status;
  if (event.old && oldChosen >= params.maxOld) return "old_cap";
  return "below_top_k";
}

export function scorePlayer(performances: PerformanceRecord[], windowEnd: string, params: Params): PlayerScore {
  const events = performances.map((p) => scoreEvent(p, windowEnd, params));
  const counted = ranked(
    selectSlots(
      events.filter((e) => e.status === "counted"),
      params,
    ),
  );
  const chosenIds = new Set(counted.map((e) => e.perf.tournament_id));
  const oldChosen = counted.filter((e) => e.old).length;
  const dropped = ranked(
    events
      .filter((e) => !chosenIds.has(e.perf.tournament_id))
      .map((e) => ({ ...e, status: droppedStatus(e, oldChosen, params) })),
  );
  const baselineSlots = params.k - counted.length;
  const total = counted.reduce((sum, e) => sum + e.rating, 0) + params.baseline * baselineSlots;
  const opposition = counted.reduce((sum, e) => sum + e.perf.avg_opp_rating, 0);
  return {
    score: total / params.k,
    counted,
    dropped,
    baselineSlots,
    avgOpposition: counted.length > 0 ? opposition / counted.length : null,
    tpr12m: pooledTpr(performances, windowEnd, params),
  };
}
