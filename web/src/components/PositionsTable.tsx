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
import { ChevronLeft, ChevronRight } from "lucide-react";
import type { KeyboardEvent, ReactNode } from "react";
import { COLUMNS, type ColumnSpec } from "../columns";
import { hasFilters } from "../filters";
import type { Position } from "../types";
import type { ViewState } from "../utils/urlState";
import type { UpdateView } from "../utils/useViewState";
import { STANDARD_ID, StandardMark, SymmetryBadge } from "./Badges";
import { ColumnHeader } from "./ColumnHeader";

export const PAGE_SIZE = 25;

const features = tableFeatures({
  rowSortingFeature,
  sortedRowModel: createSortedRowModel(),
  rowPaginationFeature,
  paginatedRowModel: createPaginatedRowModel(),
});

const helper = createColumnHelper<typeof features, Position>();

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

const PAGER_BUTTON =
  "inline-flex h-7 w-7 items-center justify-center rounded-md border border-slate-700 hover:bg-slate-800 disabled:opacity-30 disabled:hover:bg-transparent";

function cell(spec: ColumnSpec, p: Position): ReactNode {
  if (spec.id === "symmetry") return <SymmetryBadge symmetry={p.symmetry} />;
  if (spec.id === "white" || spec.id === "black") return <span className="font-mono">{spec.text(p)}</span>;
  if (spec.id === "id" && p.id === STANDARD_ID) {
    return (
      <span className="inline-flex items-center gap-1">
        <StandardMark />
        {p.id}
      </span>
    );
  }
  return spec.text(p);
}

interface PositionsTableProps {
  rows: Position[];
  total: number;
  /** True while only the first page is loaded: `rows` is shown as is, and sort, filters and paging wait for the full table. */
  pending: boolean;
  view: ViewState;
  update: UpdateView;
  configs: string[];
  selectedId: number | null;
  onSelect: (id: number) => void;
}

export function PositionsTable({ rows, total, pending, view, update, configs, selectedId, onSelect }: PositionsTableProps) {
  const pageCount = Math.max(1, Math.ceil(rows.length / PAGE_SIZE));
  const pageIndex = pending ? 0 : Math.min(view.page, pageCount - 1);
  const waiting = pending && (view.sort !== null || hasFilters(view) || view.page > 0);
  const columns = COLUMNS.filter((spec) => view.expanded || !spec.extra);
  const table = useTable({
    features,
    columns: columnDefs,
    data: rows,
    getRowId: (p) => String(p.id),
    autoResetPageIndex: false,
    state: {
      sorting: view.sort && !pending ? [{ id: view.sort.id, desc: view.sort.desc }] : [],
      pagination: { pageIndex, pageSize: PAGE_SIZE },
    },
  });

  const onRowKey = (event: KeyboardEvent<HTMLTableRowElement>, id: number) => {
    if (event.key !== "Enter" && event.key !== " ") return;
    event.preventDefault();
    onSelect(id);
  };

  return (
    <div className="min-w-0 space-y-2">
      <div className="overflow-x-auto rounded-lg border border-slate-800 bg-slate-900">
        <table className="w-full border-collapse text-xs">
          <caption className="sr-only">Analysed DFRC positions; select a row to see its details</caption>
          <thead className="bg-slate-900">
            <tr>
              {columns.map((spec) => (
                <ColumnHeader key={spec.id} spec={spec} view={view} update={update} configs={configs} />
              ))}
            </tr>
          </thead>
          <tbody>
            {table.getRowModel().rows.map((row) => {
              const p = row.original;
              const selected = p.id === selectedId;
              return (
                <tr
                  key={row.id}
                  tabIndex={0}
                  aria-selected={selected}
                  onClick={() => onSelect(p.id)}
                  onKeyDown={(e) => onRowKey(e, p.id)}
                  className={`cursor-pointer border-b border-slate-800 focus-visible:-outline-offset-2 ${
                    selected ? "bg-accent-500/25" : "hover:bg-slate-800/60"
                  }`}
                >
                  {columns.map((spec) => (
                    <td
                      key={spec.id}
                      className={`px-1.5 py-1.5 whitespace-nowrap text-slate-200 ${
                        spec.numeric ? "text-right tabular-nums" : ""
                      }`}
                    >
                      {cell(spec, p)}
                    </td>
                  ))}
                </tr>
              );
            })}
            {rows.length === 0 && (
              <tr>
                <td colSpan={columns.length} className="px-3 py-6 text-center text-slate-500">
                  No positions match the filters
                </td>
              </tr>
            )}
          </tbody>
        </table>
      </div>
      <div className="flex items-center justify-between gap-2 text-[11px] text-slate-400">
        <span className="flex items-center gap-3" aria-live="polite">
          {rows.length.toLocaleString()} of {total.toLocaleString()} positions
          {waiting && <span className="text-accent-400">Loading all positions, your sort, filters and page apply when done…</span>}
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
