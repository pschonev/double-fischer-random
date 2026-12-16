import {
  createColumnHelper,
  createPaginatedRowModel,
  createSortedRowModel,
  rowPaginationFeature,
  rowSortingFeature,
  sortFn_basic,
  sortFn_text,
  tableFeatures,
  useTable,
} from "@tanstack/react-table";
import {
  ArrowDown,
  ArrowUp,
  ChevronDown,
  ChevronLeft,
  ChevronRight,
} from "lucide-react";
import { Fragment, type KeyboardEvent } from "react";
import { PlayerDrawer } from "./PlayerDrawer";
import { missedHint, type RankedBy, type Standing } from "./standings";
import type { Params } from "./types";
import type { SortId, View } from "./urlState";
import type { UpdateView } from "./useView";

export const PAGE_SIZE = 25;

const features = tableFeatures({
  rowSortingFeature,
  sortedRowModel: createSortedRowModel(),
  rowPaginationFeature,
  paginatedRowModel: createPaginatedRowModel(),
});

const helper = createColumnHelper<typeof features, Standing>();

interface ColumnSpec {
  id: SortId;
  label: string;
  numeric: boolean;
  value: (s: Standing) => string | number | undefined;
  text: (s: Standing, k: number) => string;
}

const COLUMNS: ColumnSpec[] = [
  {
    id: "rank",
    label: "#",
    numeric: true,
    value: (s) => s.scoreRank,
    text: (s) => String(s.scoreRank),
  },
  {
    id: "player",
    label: "Player",
    numeric: false,
    value: (s) => s.info.name,
    text: (s) => s.info.name,
  },
  {
    id: "score",
    label: "ATPR score",
    numeric: true,
    value: (s) => s.result.score,
    text: (s) => s.result.score.toFixed(1),
  },
  {
    id: "tpr",
    label: "TPR 12m",
    numeric: true,
    value: (s) => s.result.tpr12m ?? undefined,
    text: (s) => (s.result.tpr12m === null ? "–" : s.result.tpr12m.toFixed(0)),
  },
  {
    id: "elo",
    label: "FIDE Elo",
    numeric: true,
    value: (s) => s.info.fide_elo,
    text: (s) => String(s.info.fide_elo),
  },
  {
    id: "events",
    label: "Events",
    numeric: true,
    value: (s) => s.result.counted.length,
    text: (s, k) => `${s.result.counted.length}/${k}`,
  },
  {
    id: "circuit",
    label: "FIDE Circuit",
    numeric: true,
    value: (s) => s.info.fide_circuit_points ?? undefined,
    text: (s) =>
      s.info.fide_circuit_points == null
        ? "–"
        : s.info.fide_circuit_points.toFixed(1),
  },
  {
    id: "opp",
    label: "Avg opp",
    numeric: true,
    value: (s) => s.result.avgOpposition ?? undefined,
    text: (s) =>
      s.result.avgOpposition === null ? "—" : s.result.avgOpposition.toFixed(0),
  },
];

const RANKED_LABELS: Record<Exclude<RankedBy, "score">, string> = {
  elo: "Elo",
  events: "Events",
  opp: "Avg opp",
  tpr: "TPR",
  circuit: "Circuit",
};

/** The rated column the table is sorted by, when that isn't the ATPR score itself. */
export function rankedBy(
  sort: View["sort"],
): Exclude<RankedBy, "score"> | null {
  const id = sort?.id;
  return id !== undefined && id in RANKED_LABELS
    ? (id as Exclude<RankedBy, "score">)
    : null;
}

function RankCell({
  s,
  by,
}: {
  s: Standing;
  by: Exclude<RankedBy, "score"> | null;
}) {
  if (by === null) return <>{s.scoreRank}</>;
  const rank = s.ranks[by];
  return <>{rank ?? "–"}</>;
}

function AtprRankCell({
  s,
  by,
}: {
  s: Standing;
  by: Exclude<RankedBy, "score">;
}) {
  const other = s.ranks[by];
  if (other === undefined) return <>{s.scoreRank}</>;
  const change = other - s.scoreRank;
  const marker =
    change > 0 ? (
      <span className="text-accent-400">▲{change}</span>
    ) : change < 0 ? (
      <span className="text-slate-500">▼{-change}</span>
    ) : (
      <span className="text-slate-500">=</span>
    );
  const title =
    change === 0
      ? "Same rank under ATPR"
      : `ATPR ranks this player ${Math.abs(change)} place${Math.abs(change) === 1 ? "" : "s"} ${change > 0 ? "higher" : "lower"} than ${RANKED_LABELS[by]}`;
  return (
    <span
      title={title}
      className="inline-flex items-baseline justify-end gap-1"
    >
      {s.scoreRank}{" "}
      <span className="inline-block min-w-[2.5em] text-left text-[10px]">
        {marker}
      </span>
    </span>
  );
}

const columnDefs = helper.columns(
  COLUMNS.map((spec) =>
    helper.accessor(spec.value, {
      id: spec.id,
      header: spec.label,
      sortFn: spec.numeric ? sortFn_basic : sortFn_text,
      sortUndefined: "last",
    }),
  ),
);

const TEXT_CELL = "px-1.5 py-1.5 whitespace-nowrap text-slate-200";
const NUMERIC_CELL = `${TEXT_CELL} text-right tabular-nums`;

const PAGER_BUTTON =
  "inline-flex h-7 w-7 items-center justify-center rounded-md border border-slate-700 hover:bg-slate-800 disabled:opacity-30 disabled:hover:bg-transparent";

function cell(spec: ColumnSpec, s: Standing, params: Params) {
  const k = params.k;
  if (spec.id === "events") {
    const hint = missedHint(s.result, params);
    if (hint === null) return spec.text(s, k);
    return (
      <span title={hint.title}>
        {spec.text(s, k)}{" "}
        <span className="text-[10px] text-slate-500">· {hint.text}</span>
      </span>
    );
  }
  if (spec.id === "player") {
    return (
      <span className="inline-flex items-baseline gap-1.5">
        {s.info.title && (
          <span className="text-[10px] font-semibold text-accent-400">
            {s.info.title}
          </span>
        )}
        <span className="font-semibold">{s.info.name}</span>
        <span className="text-[10px] text-slate-400">{s.info.fed}</span>
      </span>
    );
  }
  return spec.text(s, k);
}

interface HeaderProps {
  spec: ColumnSpec;
  sort: View["sort"];
  update: UpdateView;
  label?: string;
  sortable?: boolean;
}

function Header({
  spec,
  sort,
  update,
  label = spec.label,
  sortable = true,
}: HeaderProps) {
  const current = sort !== null && sort.id === spec.id ? sort : null;
  const direction =
    current === null ? "none" : current.desc ? "descending" : "ascending";
  const onClick = () => {
    const nextDesc =
      current === null ? spec.numeric && spec.id !== "rank" : !current.desc;
    update({ sort: { id: spec.id, desc: nextDesc }, page: 0 });
  };
  return (
    <th
      scope="col"
      aria-sort={direction}
      className={`border-b border-slate-800 px-1.5 py-1 font-semibold whitespace-nowrap text-slate-300 ${
        spec.numeric ? "text-right" : "text-left"
      }`}
    >
      {!sortable ? (
        <span className="inline-block px-0.5 py-1">{label}</span>
      ) : (
        <button
          type="button"
          onClick={onClick}
          className={`inline-flex items-center gap-0.5 rounded px-0.5 py-1 hover:text-slate-50 ${spec.numeric ? "flex-row-reverse" : ""}`}
        >
          {label}
          {direction === "ascending" && (
            <ArrowUp className="h-3 w-3" aria-hidden="true" />
          )}
          {direction === "descending" && (
            <ArrowDown className="h-3 w-3" aria-hidden="true" />
          )}
          {direction === "none" && (
            <ChevronDown className="h-3 w-3 opacity-40" aria-hidden="true" />
          )}
        </button>
      )}
    </th>
  );
}

interface LeaderboardProps {
  rows: Standing[];
  total: number;
  view: View;
  update: UpdateView;
  params: Params;
  showCircuit: boolean;
}

export function Leaderboard({
  rows,
  total,
  view,
  update,
  params,
  showCircuit,
}: LeaderboardProps) {
  const shown = COLUMNS.filter((spec) => spec.id !== "circuit" || showCircuit);
  const pageCount = Math.max(1, Math.ceil(rows.length / PAGE_SIZE));
  const pageIndex = Math.min(view.page, pageCount - 1);
  const sort = view.sort ?? { id: "rank" as const, desc: false };
  const by = rankedBy(view.sort);
  const rankSpec = COLUMNS[0];
  const table = useTable({
    features,
    columns: columnDefs,
    data: rows,
    getRowId: (s) => s.id,
    autoResetPageIndex: false,
    state: {
      sorting: [{ id: sort.id, desc: sort.desc }],
      pagination: { pageIndex, pageSize: PAGE_SIZE },
    },
  });

  const toggle = (id: string) =>
    update({ player: view.player === id ? null : id }, true);
  const onRowKey = (event: KeyboardEvent<HTMLTableRowElement>, id: string) => {
    if (event.key !== "Enter" && event.key !== " ") return;
    event.preventDefault();
    toggle(id);
  };

  return (
    <div className="min-w-0 space-y-2">
      <div className="overflow-x-auto rounded-lg border border-slate-800 bg-slate-900">
        <table className="w-full border-collapse text-xs">
          <caption className="sr-only">
            Candidates qualification leaderboard; select a row to see its events
          </caption>
          <thead className="bg-slate-900">
            <tr>
              {shown.map((spec) =>
                spec.id === "rank" && by !== null ? (
                  <Fragment key="rank">
                    <Header
                      spec={rankSpec}
                      sort={view.sort}
                      update={update}
                      label={`# ${RANKED_LABELS[by]}`}
                      sortable={false}
                    />
                    <Header
                      spec={rankSpec}
                      sort={view.sort}
                      update={update}
                      label="ATPR #"
                    />
                  </Fragment>
                ) : (
                  <Header
                    key={spec.id}
                    spec={spec}
                    sort={view.sort}
                    update={update}
                  />
                ),
              )}
            </tr>
          </thead>
          <tbody>
            {table.getRowModel().rows.map((row) => {
              const s = row.original;
              const open = view.player === s.id;
              return (
                <Fragment key={row.id}>
                  <tr
                    tabIndex={0}
                    aria-expanded={open}
                    onClick={() => toggle(s.id)}
                    onKeyDown={(e) => onRowKey(e, s.id)}
                    className={`cursor-pointer border-b border-slate-800 focus-visible:-outline-offset-2 ${
                      open ? "bg-accent-500/25" : "hover:bg-slate-800/60"
                    }`}
                  >
                    {shown.map((spec) =>
                      spec.id === "rank" ? (
                        <Fragment key="rank">
                          <td className={NUMERIC_CELL}>
                            <RankCell s={s} by={by} />
                          </td>
                          {by !== null && (
                            <td className={NUMERIC_CELL}>
                              <AtprRankCell s={s} by={by} />
                            </td>
                          )}
                        </Fragment>
                      ) : (
                        <td
                          key={spec.id}
                          className={spec.numeric ? NUMERIC_CELL : TEXT_CELL}
                        >
                          {cell(spec, s, params)}
                        </td>
                      ),
                    )}
                  </tr>
                  {open && (
                    <tr className="border-b border-slate-800 bg-slate-950/40">
                      <td
                        colSpan={shown.length + (by === null ? 0 : 1)}
                        className="p-0"
                      >
                        <PlayerDrawer standing={s} params={params} />
                      </td>
                    </tr>
                  )}
                </Fragment>
              );
            })}
            {rows.length === 0 && (
              <tr>
                <td
                  colSpan={shown.length + (by === null ? 0 : 1)}
                  className="px-3 py-6 text-center text-slate-500"
                >
                  No players match the search
                </td>
              </tr>
            )}
          </tbody>
        </table>
      </div>
      <div className="flex items-center justify-between gap-2 text-[11px] text-slate-400">
        <span aria-live="polite">
          {rows.length.toLocaleString()} of {total.toLocaleString()} players
        </span>
        <nav aria-label="Pages" className="flex items-center gap-2">
          <button
            type="button"
            aria-label="Previous page"
            disabled={pageIndex === 0}
            onClick={() => update({ page: pageIndex - 1 })}
            className={PAGER_BUTTON}
          >
            <ChevronLeft className="h-4 w-4" />
          </button>
          <span>
            Page {pageIndex + 1} of {pageCount}
          </span>
          <button
            type="button"
            aria-label="Next page"
            disabled={pageIndex >= pageCount - 1}
            onClick={() => update({ page: pageIndex + 1 })}
            className={PAGER_BUTTON}
          >
            <ChevronRight className="h-4 w-4" />
          </button>
        </nav>
      </div>
    </div>
  );
}
