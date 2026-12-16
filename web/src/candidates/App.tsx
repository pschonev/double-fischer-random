import { Calculator, Search, SlidersHorizontal, X } from "lucide-react";
import { useEffect, useMemo, useState } from "react";
import { ThemeToggle } from "../components/ThemeToggle";
import { AtprInfoModal } from "./AtprInfoModal";
import { ControlPanel } from "./ControlPanel";
import { DEFAULT_PARAMS } from "./scoring";
import { Leaderboard } from "./Leaderboard";
import { computeStandings, groupByPlayer } from "./standings";
import type { Dataset } from "./types";
import { useView } from "./useView";

type Loaded =
  | { state: "loading" }
  | { state: "error"; message: string }
  | { state: "ready"; data: Dataset };

const DATA_PATH = "./performances.json";

function useDataset(): Loaded {
  const [loaded, setLoaded] = useState<Loaded>({ state: "loading" });
  useEffect(() => {
    fetch(DATA_PATH)
      .then((response) => {
        if (!response.ok)
          throw new Error(
            `${DATA_PATH}: ${response.status} ${response.statusText}`,
          );
        return response.json() as Promise<Dataset>;
      })
      .then(
        (data) => setLoaded({ state: "ready", data }),
        (error: unknown) =>
          setLoaded({ state: "error", message: String(error) }),
      );
  }, []);
  return loaded;
}

function Message({ children }: { children: string }) {
  return (
    <p className="rounded-lg border border-slate-800 px-4 py-10 text-center text-sm text-slate-400">
      {children}
    </p>
  );
}

function matches(query: string, name: string, fed: string): boolean {
  const q = query.trim().toLowerCase();
  return (
    q === "" ||
    name.toLowerCase().includes(q) ||
    fed.toLowerCase().startsWith(q)
  );
}

export default function App() {
  const loaded = useDataset();
  const [view, update] = useView();
  const [infoOpen, setInfoOpen] = useState(false);
  const [settingsOpen, setSettingsOpen] = useState(false);
  const customised =
    JSON.stringify(view.params) !== JSON.stringify(DEFAULT_PARAMS);
  const data = loaded.state === "ready" ? loaded.data : null;
  const byPlayer = useMemo(
    () => (data ? groupByPlayer(data.performances) : null),
    [data],
  );
  const standings = useMemo(
    () =>
      data && byPlayer ? computeStandings(data, byPlayer, view.params) : [],
    [data, byPlayer, view.params],
  );
  const rows = useMemo(
    () =>
      standings.filter((s) => matches(view.search, s.info.name, s.info.fed)),
    [standings, view.search],
  );

  return (
    <div className="mx-auto max-w-[1200px] space-y-3 p-3 sm:p-4">
      <header className="flex flex-wrap items-center gap-x-4 gap-y-2">
        <div className="shrink-0">
          <h1 className="text-lg font-bold text-slate-100">
            Candidates ATPR tracker
          </h1>
          <p className="text-[11px] text-slate-400">
            {data
              ? `Best-${view.params.k} adjusted performance as of ${data.window_end}`
              : "Best-N ATPR"}
          </p>
        </div>
        <label className="relative order-last w-full min-w-0 sm:order-none sm:w-auto sm:max-w-md sm:flex-1">
          <span className="sr-only">Search by player name or federation</span>
          <Search
            className="pointer-events-none absolute top-1/2 left-2.5 h-4 w-4 -translate-y-1/2 text-slate-400"
            aria-hidden="true"
          />
          <input
            type="search"
            value={view.search}
            onChange={(e) => update({ search: e.target.value, page: 0 })}
            placeholder="Search player or federation"
            className="h-9 w-full rounded-lg border border-slate-700 bg-slate-900 pr-2 pl-8 text-xs text-slate-100 placeholder-slate-500"
          />
        </label>
        {view.search !== "" && (
          <button
            type="button"
            onClick={() => update({ search: "", page: 0 })}
            className="inline-flex h-9 items-center gap-1 rounded-lg px-2 text-xs text-accent-400 hover:bg-slate-800"
          >
            <X className="h-3.5 w-3.5" aria-hidden="true" />
            Clear search
          </button>
        )}
        <div className="ml-auto flex items-center gap-2">
          <button
            type="button"
            onClick={() => setSettingsOpen((open) => !open)}
            aria-expanded={settingsOpen}
            aria-controls="atpr-settings"
            className={`inline-flex h-9 items-center gap-1.5 rounded-lg border px-3 text-xs hover:bg-slate-800 ${
              settingsOpen
                ? "border-accent-500 text-slate-100"
                : "border-slate-700 text-slate-200"
            }`}
          >
            <SlidersHorizontal
              className="h-4 w-4 text-accent-400"
              aria-hidden="true"
            />
            Settings
            {customised && (
              <span
                className="h-1.5 w-1.5 rounded-full bg-accent-400"
                title="Changed from the default"
              />
            )}
          </button>
          <button
            type="button"
            onClick={() => setInfoOpen(true)}
            className="inline-flex h-9 items-center gap-1.5 rounded-lg border border-slate-700 px-3 text-xs text-slate-200 hover:bg-slate-800"
          >
            <Calculator
              className="h-4 w-4 text-accent-400"
              aria-hidden="true"
            />
            How ATPR works
          </button>
          <ThemeToggle />
        </div>
      </header>
      {data?.fixture && (
        <p
          role="status"
          className="rounded-lg border border-accent-500 bg-accent-500/15 px-3 py-2 text-xs text-slate-100"
        >
          Fixture data: fictional placeholder players and results, not real.
          Real data comes from the TWIC/FIDE pipeline.
        </p>
      )}
      <main className="space-y-3">
        {loaded.state === "loading" && <Message>Loading performances…</Message>}
        {loaded.state === "error" && (
          <Message>{`Could not load the data (${loaded.message}).`}</Message>
        )}
        {data && (
          <>
            {settingsOpen && (
              <div id="atpr-settings">
                <ControlPanel
                  params={view.params}
                  onChange={(params) => update({ params, page: 0 })}
                />
              </div>
            )}
            <Leaderboard
              rows={rows}
              total={standings.length}
              view={view}
              update={update}
              params={view.params}
              showCircuit={Object.values(data.players).some(
                (p) => p.fide_circuit_points != null,
              )}
            />
          </>
        )}
      </main>
      {infoOpen && (
        <AtprInfoModal
          onClose={() => setInfoOpen(false)}
          params={view.params}
        />
      )}
    </div>
  );
}
