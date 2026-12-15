import { useState } from "react";
import { ChevronDown, ChevronRight } from "lucide-react";
import type { Standing } from "./standings";
import { eventReason, groupEvents, pooledLabel, weightLabel } from "./standings";
import type { Params, ScoredEvent } from "./types";

const PILL = "inline-block rounded border px-1.5 py-0.5 text-[10px] leading-none font-semibold tracking-wide uppercase";
const COLUMNS = ["Date", "Event", "Tags", "Games", "Score", "Avg opp", "Weight", "Effective", "Reason"];
const NUMERIC = new Set(["Games", "Score", "Avg opp", "Weight", "Effective"]);

interface Section {
  title: string;
  events: ScoredEvent[];
  slots: number;
}

function Pill({ children }: { children: string }) {
  return <span className={`${PILL} border-slate-600 text-slate-400`}>{children}</span>;
}

function EventRow({ e, params }: { e: ScoredEvent; params: Params }) {
  const pooled = pooledLabel(e.perf);
  const parts = e.perf.parts ?? [];
  return (
    <tr className="border-t border-slate-800 text-slate-200">
      <td className="px-1.5 py-1 whitespace-nowrap tabular-nums">{e.perf.end_date}</td>
      <td className="px-1.5 py-1">
        <div>{e.perf.event_name}</div>
        {pooled !== null && (
          <div className="text-[10px] text-slate-500" title={parts.join("\n")}>
            {pooled}
            {parts.length > 0 && `: ${parts.join(", ")}`}
          </div>
        )}
      </td>
      <td className="space-x-1 px-1.5 py-1 whitespace-nowrap">
        <Pill>{e.perf.format}</Pill>
        {e.perf.team && <Pill>team</Pill>}
      </td>
      <td className="px-1.5 py-1 text-right tabular-nums">{e.perf.games}</td>
      <td className="px-1.5 py-1 text-right tabular-nums">{e.perf.score}</td>
      <td className="px-1.5 py-1 text-right tabular-nums">{e.perf.avg_opp_rating.toFixed(0)}</td>
      <td className="px-1.5 py-1 text-right whitespace-nowrap tabular-nums">{weightLabel(e.weight)}</td>
      <td className="px-1.5 py-1 text-right font-semibold tabular-nums">{e.rating.toFixed(0)}</td>
      <td className="px-1.5 py-1 text-accent-400">{eventReason(e, params)}</td>
    </tr>
  );
}

function GroupHeader({ title, count, toggle }: { title: string; count: number; toggle?: { open: boolean; flip: () => void } }) {
  const label = `${title} (${count})`;
  return (
    <tr className="bg-slate-900">
      <th scope="rowgroup" colSpan={COLUMNS.length} className="px-1.5 py-1 text-left text-[11px] font-semibold tracking-wider text-slate-400 uppercase">
        {toggle === undefined ? (
          label
        ) : (
          <button type="button" aria-expanded={toggle.open} onClick={toggle.flip} className="inline-flex items-center gap-1 uppercase">
            {toggle.open ? <ChevronDown className="h-3 w-3" aria-hidden="true" /> : <ChevronRight className="h-3 w-3" aria-hidden="true" />}
            {label}
          </button>
        )}
      </th>
    </tr>
  );
}

interface PlayerDrawerProps {
  standing: Standing;
  params: Params;
}

export function PlayerDrawer({ standing, params }: PlayerDrawerProps) {
  const { result, info } = standing;
  const [showOutside, setShowOutside] = useState(false);
  const groups = groupEvents(result);
  const sections: Section[] = [
    { title: `Counted ${result.counted.length}/${params.k}`, events: groups.counted, slots: result.baselineSlots },
    { title: `Eligible but not in top ${params.k}`, events: groups.belowTopK, slots: 0 },
    { title: "Ineligible", events: groups.ineligible, slots: 0 },
  ];
  return (
    <div className="space-y-3 p-3">
      <p className="text-[11px] text-slate-400">
        {info.name} · FIDE Elo rank {standing.eloRank} · model rank {standing.scoreRank} · score {result.score.toFixed(1)}
        {result.tpr12m !== null && ` · TPR 12m ${result.tpr12m.toFixed(0)}`}
      </p>
      <div className="overflow-x-auto">
        <table className="w-full border-collapse text-xs">
          <caption className="sr-only">All tournaments of {info.name} in the data range, newest first, by scoring outcome</caption>
          <thead>
            <tr className="text-slate-400">
              {COLUMNS.map((name) => (
                <th key={name} scope="col" className={`px-1.5 py-1 font-semibold ${NUMERIC.has(name) ? "text-right" : "text-left"}`}>
                  {name}
                </th>
              ))}
            </tr>
          </thead>
          {sections.map(({ title, events, slots }) => (
            <tbody key={title}>
              <GroupHeader title={title} count={events.length} />
              {events.map((e) => (
                <EventRow key={e.perf.tournament_id} e={e} params={params} />
              ))}
              {Array.from({ length: slots }, (_, i) => (
                <tr key={`empty-${i}`} className="border-t border-slate-800 text-slate-400">
                  <td colSpan={COLUMNS.length} className="px-1.5 py-1">
                    Empty slot → placeholder {params.baseline}
                  </td>
                </tr>
              ))}
              {events.length === 0 && slots === 0 && (
                <tr>
                  <td colSpan={COLUMNS.length} className="px-1.5 py-1 text-slate-500">
                    None
                  </td>
                </tr>
              )}
            </tbody>
          ))}
          <tbody>
            <GroupHeader
              title="Outside window"
              count={groups.outside.length}
              toggle={{ open: showOutside, flip: () => setShowOutside(!showOutside) }}
            />
            {showOutside && groups.outside.map((e) => <EventRow key={e.perf.tournament_id} e={e} params={params} />)}
          </tbody>
        </table>
      </div>
    </div>
  );
}
