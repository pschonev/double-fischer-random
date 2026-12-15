import { COLUMNS, type ColumnId } from "../columns";
import { N_FRC } from "../siblings";

/** Raw filter text per column: "min:max" for ranges, comma separated values for lists, plain text otherwise. */
export type ColumnFilters = Partial<Record<ColumnId, string>>;

export interface SortState {
  id: ColumnId;
  desc: boolean;
}

/** Everything the page shows that can be shared in a link. */
export interface ViewState {
  id: number | null;
  search: string;
  filters: ColumnFilters;
  sort: SortState | null;
  page: number; // 0-based
  expanded: boolean;
}

const FILTER_PREFIX = "f_";

function parseId(raw: string | null): number | null {
  if (raw === null || !/^\d+$/.test(raw)) return null;
  const id = Number(raw);
  return id < N_FRC * N_FRC ? id : null;
}

function parseSort(raw: string | null): SortState | null {
  if (raw === null) return null;
  const desc = raw.startsWith("-");
  const name = desc ? raw.slice(1) : raw;
  const spec = COLUMNS.find((c) => c.id === name);
  return spec ? { id: spec.id, desc } : null;
}

export function parseView(search: string): ViewState {
  const params = new URLSearchParams(search);
  const page = Number(params.get("page") ?? "1");
  const filters: ColumnFilters = {};
  for (const spec of COLUMNS) {
    const raw = params.get(FILTER_PREFIX + spec.id);
    if (spec.filter !== null && raw) filters[spec.id] = raw;
  }
  return {
    id: parseId(params.get("id")),
    search: params.get("q") ?? "",
    filters,
    sort: parseSort(params.get("sort")),
    page: Number.isInteger(page) && page > 1 ? page - 1 : 0,
    expanded: params.get("cols") === "all",
  };
}

export function viewToSearch(view: ViewState): string {
  const params = new URLSearchParams();
  if (view.id !== null) params.set("id", String(view.id));
  if (view.search !== "") params.set("q", view.search);
  for (const [id, raw] of Object.entries(view.filters)) params.set(FILTER_PREFIX + id, raw);
  if (view.sort !== null) params.set("sort", `${view.sort.desc ? "-" : ""}${view.sort.id}`);
  if (view.page > 0) params.set("page", String(view.page + 1));
  if (view.expanded) params.set("cols", "all");
  const text = params.toString();
  return text === "" ? "" : `?${text}`;
}

export function writeView(view: ViewState, push: boolean): void {
  const url = `${window.location.pathname}${viewToSearch(view)}${window.location.hash}`;
  if (push) window.history.pushState(null, "", url);
  else window.history.replaceState(null, "", url);
}
