export type Format = "open" | "closed";
export type Status =
  | "counted"
  | "below_top_k"
  | "old_cap"
  | "outside_window"
  | "team_event"
  | "min_games"
  | "open_floor"
  | "closed_floor";

/** performances.json (see docs/candidates.md); mirrors src/candidates/models.py. */
export interface PlayerInfo {
  name: string;
  fed: string;
  title: string;
  fide_elo: number;
  fide_circuit_points?: number | null;
}

export interface PerformanceRecord {
  fide_id: string;
  tournament_id: string;
  event_name: string;
  end_date: string;
  format: Format;
  games: number;
  score: number;
  avg_opp_rating: number;
  tar?: number | null;
  max_fed_share?: number | null;
  team?: boolean;
  /** Source events (event, site, date cluster) the player's games were pooled from; absent means 1. */
  pooled?: number;
  /** Distinct source event names when more than one; absent when not pooled across names. */
  parts?: string[];
}

export interface Dataset {
  fixture?: boolean;
  generated_at: string;
  window_start: string;
  window_end: string;
  players: Record<string, PlayerInfo>;
  performances: PerformanceRecord[];
}

export interface Params {
  windowMonths: number;
  tailMonths: number;
  k: number;
  d: number;
  anchor: number;
  /** Max slots from events older than 365 days; MAX_OLD_OFF (10) means no cap. */
  maxOld: number;
  minOpen: number;
  openFloor: number;
  closedFloor: number;
  alpha: number;
  minGames: number;
  baseline: number;
  includeTeam: boolean;
}

export interface ScoredEvent {
  perf: PerformanceRecord;
  weight: number;
  old: boolean;
  atpr: number;
  rating: number;
  rawTpr: number;
  status: Status;
}

export interface PlayerScore {
  score: number;
  counted: ScoredEvent[];
  dropped: ScoredEvent[];
  baselineSlots: number;
  avgOpposition: number | null;
  tpr12m: number | null;
}
