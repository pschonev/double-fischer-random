import { SLIDERS, TEAM_URL } from "./controls";
import { DEFAULT_PARAMS } from "./scoring";
import type { Params } from "./types";

export type SortId = "rank" | "player" | "elo" | "score" | "events" | "opp" | "tpr" | "circuit" | "delta";

export interface SortState {
  id: SortId;
  desc: boolean;
}

/** Everything the page shows that can be shared in a link. */
export interface View {
  params: Params;
  search: string;
  page: number; // 0-based
  player: string | null;
  sort: SortState | null;
}

const SORT_IDS: SortId[] = ["rank", "player", "elo", "score", "events", "opp", "tpr", "circuit", "delta"];

function parseSort(raw: string | null): SortState | null {
  if (raw === null) return null;
  const desc = raw.startsWith("-");
  const id = SORT_IDS.find((s) => s === (desc ? raw.slice(1) : raw));
  return id ? { id, desc } : null;
}

function parseParams(params: URLSearchParams): Params {
  const team = params.get(TEAM_URL);
  const result: Params = { ...DEFAULT_PARAMS, includeTeam: team === null ? DEFAULT_PARAMS.includeTeam : team === "1" };
  for (const { key, url, min, max } of SLIDERS) {
    const raw = params.get(url);
    const value = raw === null ? Number.NaN : Number(raw);
    if (Number.isFinite(value)) result[key] = Math.min(max, Math.max(min, value));
  }
  return result;
}

export function parseView(search: string): View {
  const query = new URLSearchParams(search);
  const page = Number(query.get("page") ?? "1");
  return {
    params: parseParams(query),
    search: query.get("q") ?? "",
    page: Number.isInteger(page) && page > 1 ? page - 1 : 0,
    player: query.get("player"),
    sort: parseSort(query.get("sort")),
  };
}

export function viewToSearch(view: View): string {
  const query = new URLSearchParams();
  for (const { key, url } of SLIDERS) {
    if (view.params[key] !== DEFAULT_PARAMS[key]) query.set(url, String(view.params[key]));
  }
  if (view.params.includeTeam !== DEFAULT_PARAMS.includeTeam) query.set(TEAM_URL, view.params.includeTeam ? "1" : "0");
  if (view.search !== "") query.set("q", view.search);
  if (view.player !== null) query.set("player", view.player);
  if (view.sort !== null) query.set("sort", `${view.sort.desc ? "-" : ""}${view.sort.id}`);
  if (view.page > 0) query.set("page", String(view.page + 1));
  const text = query.toString();
  return text === "" ? "" : `?${text}`;
}

export function writeView(view: View, push: boolean): void {
  const url = `${window.location.pathname}${viewToSearch(view)}${window.location.hash}`;
  if (push) window.history.pushState(null, "", url);
  else window.history.replaceState(null, "", url);
}
