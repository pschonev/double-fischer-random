import { BookOpen, X } from "lucide-react";
import { useEffect, useId } from "react";
import { OPERATION_CODES, operationName } from "../siblings";
import type { ScoreDefinition } from "../types";

interface Entry {
  term: string;
  text: string;
}

interface Section {
  heading: string;
  entries: Entry[];
}

const SECTIONS: Section[] = [
  {
    heading: "Positions",
    entries: [
      { term: "Setup", text: "The order of the eight back-rank pieces for one colour. There are 960 (the Chess960 setups), numbered 0 to 959." },
      { term: "Position", text: "A pair of setups (White's, Black's). There are 960 x 960 = 921,600." },
      { term: "DFRC id", text: "One number per position, 0 to 921,599. The standard chess position is 518." },
    ],
  },
  {
    heading: "Symmetry types",
    entries: [
      { term: "Mirrored", text: "White and Black have the same setup (example: 518)." },
      { term: "Flipped", text: "Black's setup is White's read in reverse order; the position looks identical after turning the board by 180 degrees (example: 498255)." },
      { term: "Asymmetric", text: "Everything else." },
    ],
  },
  {
    heading: "Siblings",
    entries: [
      { term: "Siblings", text: "All positions that can be reached from each other by swapping the setups or reversing one or both of them: 4 or 8 including the position itself. There is no hierarchy among them." },
      { term: "Group id", text: "The smallest id in the sibling group. Only a label." },
      { term: "Operation code", text: "Three letters (S, W, B; a dash for an operation not applied) telling how a sibling is reached from the group id member." },
      ...OPERATION_CODES.map((code) => ({ term: code, text: operationName(code) })),
    ],
  },
  {
    heading: "Scores",
    entries: [
      { term: "Root eval", text: "The engine's evaluation of the starting position, in pawns from White's view. Mate is shown as #n." },
      { term: "Balance", text: "How close the root eval is to equal, from 0 to 1. 1 means balanced." },
      { term: "Sharpness", text: "How likely a side is to run into a spot in the opening where only one move keeps the game level. A move counts as playable up to about 0.2 pawns worse than the best and as a mistake from about 0.7 pawns worse; obvious blunders do not count as options. 0 means there is always a good alternative, 1 means a trap on the main line. Shown for White, for Black and for both together (the worse side dominates)." },
      { term: "Playability", text: "Balance and the opposite of sharpness combined (harmonic mean), so a position needs both. Positions that were only analysed at the root have no sharpness and show 0." },
    ],
  },
];

interface GlossaryModalProps {
  open: boolean;
  onClose: () => void;
  score: ScoreDefinition;
}

function GlossaryDialog({ onClose, score }: Omit<GlossaryModalProps, "open">) {
  const titleId = useId();

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") onClose();
    };
    const previousOverflow = document.body.style.overflow;
    document.body.style.overflow = "hidden";
    document.addEventListener("keydown", onKey);
    return () => {
      document.body.style.overflow = previousOverflow;
      document.removeEventListener("keydown", onKey);
    };
  }, [onClose]);

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-slate-950/70 p-2 backdrop-blur-sm sm:p-6"
      onMouseDown={(e) => {
        if (e.target === e.currentTarget) onClose();
      }}
    >
      <div
        role="dialog"
        aria-modal="true"
        aria-labelledby={titleId}
        className="flex h-full w-full max-w-3xl flex-col overflow-hidden rounded-2xl border border-slate-700 bg-slate-900 shadow-2xl"
      >
        <div className="flex shrink-0 items-center justify-between gap-2 border-b border-slate-800 p-3 sm:p-4">
          <div className="flex items-center gap-2">
            <BookOpen className="h-4 w-4 text-accent-400" aria-hidden="true" />
            <h2 id={titleId} className="text-base font-semibold text-slate-100">
              Glossary
            </h2>
          </div>
          <button
            type="button"
            onClick={onClose}
            aria-label="Close glossary"
            autoFocus
            className="inline-flex h-9 w-9 items-center justify-center rounded-lg text-slate-400 hover:bg-slate-800 hover:text-slate-50"
          >
            <X className="h-4 w-4" />
          </button>
        </div>
        <div className="min-h-0 flex-1 space-y-6 overflow-y-auto p-3 sm:p-4">
          {SECTIONS.map((section) => (
            <section key={section.heading} aria-label={section.heading}>
              <h3 className="mb-2 text-xs font-semibold tracking-wider text-slate-400 uppercase">{section.heading}</h3>
              <dl className="grid gap-2 sm:grid-cols-2">
                {section.entries.map((entry) => (
                  <div key={entry.term} className="rounded-lg border border-slate-800 bg-slate-950/40 p-3">
                    <dt className="text-sm font-bold text-slate-100">{entry.term}</dt>
                    <dd className="mt-1 text-xs text-slate-200">{entry.text}</dd>
                  </div>
                ))}
              </dl>
            </section>
          ))}
          <p className="text-[11px] text-slate-400">
            Scores are computed with the <span className="font-mono">{score.variant}</span> sharpness variant; balance
            1 − (eval / {score.balance_zero_at} cp)², 0 beyond. The full definition is in meta.json.
          </p>
        </div>
      </div>
    </div>
  );
}

/** Modal glossary of positions, siblings and scores. */
export function GlossaryModal({ open, onClose, score }: GlossaryModalProps) {
  if (!open) return null;
  return <GlossaryDialog onClose={onClose} score={score} />;
}
