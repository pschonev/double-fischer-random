import { BookOpen, Search, X } from "lucide-react";
import { useEffect, useMemo, useState } from "react";
import { STANDARD_ID } from "./components/Badges";
import { GlossaryModal } from "./components/GlossaryModal";
import { PositionDetail } from "./components/PositionDetail";
import { PositionsTable } from "./components/PositionsTable";
import { ThemeToggle } from "./components/ThemeToggle";
import { loadFirstPage, loadFullTable } from "./data";
import { applyFilters, hasFilters } from "./filters";
import { formatDateTime } from "./format";
import type { Dataset } from "./types";
import type { ViewState } from "./utils/urlState";
import { type UpdateView, useViewState } from "./utils/useViewState";

type Loaded = { state: "loading" } | { state: "error"; message: string } | { state: "ready"; data: Dataset };

/** First page and meta first, then the full table in the background. */
function useDataset(): Loaded {
  const [loaded, setLoaded] = useState<Loaded>({ state: "loading" });
  useEffect(() => {
    let cancelled = false;
    const fail = (error: unknown) => {
      if (!cancelled) setLoaded({ state: "error", message: String(error) });
    };
    loadFirstPage().then((first) => {
      if (cancelled) return;
      setLoaded({ state: "ready", data: first });
      loadFullTable(first.meta).then((full) => {
        if (!cancelled) setLoaded({ state: "ready", data: full });
      }, fail);
    }, fail);
    return () => {
      cancelled = true;
    };
  }, []);
  return loaded;
}

function Message({ children }: { children: string }) {
  return <p className="rounded-lg border border-slate-800 px-4 py-10 text-center text-sm text-slate-400">{children}</p>;
}

interface ExplorerProps {
  data: Dataset;
  view: ViewState;
  update: UpdateView;
}

function Explorer({ data, view, update }: ExplorerProps) {
  const pending = !data.complete;
  // The first page is the default view; sort, filters and search apply once the full table is there.
  const filtered = useMemo(() => (pending ? data.rows : applyFilters(data.rows, view)), [pending, data.rows, view]);
  const configs = useMemo(() => Object.keys(data.meta.configs), [data.meta.configs]);
  const selectedId = view.id ?? STANDARD_ID;
  const select = (id: number) => update({ id }, true);

  useEffect(() => {
    if (view.id === null) update({ id: STANDARD_ID });
  }, [view.id, update]);

  if (data.rows.length === 0) return <Message>No analysed positions yet</Message>;

  return (
    <div className="grid grid-cols-1 gap-4 lg:grid-cols-[minmax(0,1fr)_minmax(0,1fr)] xl:grid-cols-[minmax(0,4fr)_minmax(0,3fr)] 2xl:grid-cols-[minmax(0,11fr)_minmax(0,9fr)]">
      <PositionsTable
        rows={filtered}
        total={data.meta.n_positions}
        pending={pending}
        view={view}
        update={update}
        configs={configs}
        selectedId={selectedId}
        onSelect={select}
      />
      <aside className="order-first min-w-0 lg:order-last lg:self-start lg:top-3 lg:[@media(min-height:900px)]:sticky">
        <PositionDetail id={selectedId} byId={data.byId} complete={data.complete} onSelect={select} />
      </aside>
    </div>
  );
}

export default function App() {
  const loaded = useDataset();
  const [view, update] = useViewState();
  const [glossaryOpen, setGlossaryOpen] = useState(false);
  const meta = loaded.state === "ready" ? loaded.data.meta : null;

  return (
    <div className="mx-auto max-w-[1600px] space-y-3 p-3 sm:p-4">
      <header className="flex flex-wrap items-center gap-x-4 gap-y-2">
        <div className="shrink-0">
          <h1 className="text-lg font-bold text-slate-100">DFRC explorer</h1>
          <p className="text-[11px] text-slate-400">
            {meta ? `${meta.n_positions.toLocaleString()} positions · built ${formatDateTime(meta.generated_at)}` : "Double Fischer Random"}
          </p>
        </div>
        <label className="relative order-last w-full min-w-0 sm:order-none sm:w-auto sm:max-w-md sm:flex-1">
          <span className="sr-only">Search by id, setup or White/Black pair</span>
          <Search className="pointer-events-none absolute top-1/2 left-2.5 h-4 w-4 -translate-y-1/2 text-slate-400" aria-hidden="true" />
          <input
            type="search"
            value={view.search}
            onChange={(e) => update({ search: e.target.value, page: 0 })}
            placeholder="Search id, setup, or White/Black pair like 518/*"
            className="h-9 w-full rounded-lg border border-slate-700 bg-slate-900 pr-2 pl-8 text-xs text-slate-100 placeholder-slate-500"
          />
        </label>
        <div className="flex items-center gap-2">
          {hasFilters(view) && (
            <button
              type="button"
              onClick={() => update({ search: "", filters: {}, page: 0 })}
              className="inline-flex h-9 items-center gap-1 rounded-lg px-2 text-xs text-accent-400 hover:bg-slate-800"
            >
              <X className="h-3.5 w-3.5" aria-hidden="true" />
              Clear filters
            </button>
          )}
          <button
            type="button"
            onClick={() => update({ expanded: !view.expanded })}
            aria-pressed={view.expanded}
            title={view.expanded ? "Show fewer columns" : "Show more columns"}
            className="inline-flex h-9 items-center gap-1 rounded-lg border border-slate-700 px-2.5 font-mono text-xs text-slate-200 hover:bg-slate-800"
          >
            {view.expanded ? "<<" : ">>"}
            <span className="font-sans text-[11px] text-slate-400">{view.expanded ? "fewer columns" : "more columns"}</span>
          </button>
        </div>
        <div className="ml-auto flex items-center gap-2">
          <button
            type="button"
            onClick={() => setGlossaryOpen(true)}
            className="inline-flex h-9 items-center gap-1.5 rounded-lg border border-slate-700 px-3 text-xs text-slate-200 hover:bg-slate-800"
          >
            <BookOpen className="h-4 w-4 text-accent-400" aria-hidden="true" />
            Glossary
          </button>
          <ThemeToggle />
        </div>
      </header>
      <main>
        {loaded.state === "loading" && <Message>Loading positions…</Message>}
        {loaded.state === "error" && (
          <Message>{`Could not load the data (${loaded.message}). Run "uv run poe web-export" first.`}</Message>
        )}
        {loaded.state === "ready" && <Explorer data={loaded.data} view={view} update={update} />}
      </main>
      {meta && <GlossaryModal open={glossaryOpen} onClose={() => setGlossaryOpen(false)} score={meta.score} />}
    </div>
  );
}
