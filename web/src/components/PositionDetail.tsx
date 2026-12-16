import { ExternalLink } from "lucide-react";
import type { ReactNode } from "react";
import { formatDate, formatEval, formatScore } from "../format";
import { lichessAnalysisUrl } from "../lichess";
import { fenOfIds } from "../setups";
import { dfrcToChess960, symmetryType } from "../siblings";
import type { Position } from "../types";
import { useTheme } from "../utils/ThemeProvider";
import { STANDARD_ID, StandardMark, SymmetryBadge } from "./Badges";
import { LichessEmbed } from "./LichessEmbed";
import { SiblingList } from "./SiblingList";

interface PositionDetailProps {
  id: number;
  byId: Map<number, Position>;
  /** False while only the first page is loaded: a missing id may still arrive. */
  complete: boolean;
  onSelect: (id: number) => void;
}

function Fact({ label, children }: { label: string; children: ReactNode }) {
  return (
    <div className="flex items-baseline justify-between gap-3 border-b border-slate-800 py-0.5">
      <dt className="text-slate-400">{label}</dt>
      <dd className="text-right text-slate-100 tabular-nums">{children}</dd>
    </div>
  );
}

function Scores({ p }: { p: Position }) {
  const meta = [p.run.name || null, p.run.config, p.run.engine, formatDate(p.run.analysed_to)];
  return (
    <div className="space-y-1">
      <dl className="grid grid-cols-2 gap-x-4 text-xs">
        <Fact label="Eval">{formatEval(p.rootCp, p.rootMate)}</Fact>
        <Fact label="Balance">{formatScore(p.balance)}</Fact>
        <Fact label="Sharpness W">{formatScore(p.sharpWhite)}</Fact>
        <Fact label="Sharpness B">{formatScore(p.sharpBlack)}</Fact>
        <Fact label="Sharpness total">{formatScore(p.sharpTotal)}</Fact>
        <Fact label="Playability">{formatScore(p.playability)}</Fact>
      </dl>
      <p className="text-[11px] text-slate-400">{meta.filter((part) => part !== null).join(" · ")}</p>
      {p.sharpTotal === null && (
        <p className="text-[11px] text-slate-400">Root only (not balanced enough to expand): no sharpness, playability 0.</p>
      )}
    </div>
  );
}

export function PositionDetail({ id, byId, complete, onSelect }: PositionDetailProps) {
  const analysed = byId.get(id);
  const { mode } = useTheme();
  const [whiteId, blackId] = dfrcToChess960(id);
  const fen = fenOfIds(whiteId, blackId);

  return (
    <section aria-label={`Position ${id}`} className="space-y-2.5 rounded-lg border border-slate-800 bg-slate-900 p-3">
      <h2 className="flex items-center gap-2 text-base font-semibold text-slate-100">
        Position {id}
        <SymmetryBadge symmetry={symmetryType(id)} />
        {id === STANDARD_ID && <StandardMark />}
      </h2>

      <div className="space-y-1.5">
        <LichessEmbed id={id} fen={fen} bg={mode} />
        <a
          href={lichessAnalysisUrl(fen)}
          target="_blank"
          rel="noopener noreferrer"
          className="inline-flex items-center gap-1 text-[11px] text-accent-400 underline underline-offset-2 hover:text-accent-300"
        >
          <ExternalLink className="h-3 w-3" aria-hidden="true" />
          Open on Lichess
        </a>
      </div>

      {analysed ? (
        <Scores p={analysed} />
      ) : (
        <p className="text-xs text-slate-400">
          {complete ? "This position has not been analysed yet." : "Loading all positions…"}
        </p>
      )}

      <SiblingList currentId={id} byId={byId} complete={complete} onSelect={onSelect} />
    </section>
  );
}
