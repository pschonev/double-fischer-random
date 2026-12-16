import { Calculator, X } from "lucide-react";
import { useEffect, useId } from "react";
import { MAX_OLD_OFF } from "./scoring";
import type { Params } from "./types";

interface Section {
  heading: string;
  items: string[];
}

function sections(p: Params): Section[] {
  const tail =
    p.tailMonths > 0
      ? `Months ${p.windowMonths}–${p.windowMonths + p.tailMonths}: weight falls linearly to 0, pulling the result towards ${p.anchor}.`
      : `Older events don't count (hard cutoff).`;
  return [
    {
      heading: "Per event",
      items: [
        "TPR: the rating at which your score against that field is the expected score.",
        `ATPR adds ${p.d} virtual draw${p.d === 1 ? "" : "s"} against a ${p.anchor} opponent, so short or extreme results (7/7) count less.`,
        ...(p.alpha > 0
          ? [`Bonus: ${p.alpha} × points of field average (TAR) above 2650.`]
          : []),
      ],
    },
    {
      heading: "Time window",
      items: [`Last ${p.windowMonths} months: full weight.`, tail],
    },
    {
      heading: "Eligible events",
      items: [
        "Classical only: no rapid, blitz, Armageddon, tiebreaks or 960.",
        `At least ${p.minGames} games.`,
        `Field average (opponents' rating): open ≥ ${p.openFloor}, closed ≥ ${p.closedFloor}.`,
        p.includeTeam
          ? "Team events count; a league season (e.g. Bundesliga) is pooled into one event per player."
          : "Team events don't count.",
      ],
    },
    {
      heading: "Final score",
      items: [
        `Average of your best ${p.k} eligible events.`,
        ...(p.minOpen > 0
          ? [
              `At least ${p.minOpen} slot${p.minOpen === 1 ? "" : "s"} must be an open; if you have none, that slot is empty.`,
            ]
          : []),
        ...(p.maxOld < MAX_OLD_OFF
          ? [`At most ${p.maxOld} events older than 12 months.`]
          : []),
        `Each empty slot counts as ${p.baseline}, so playing too little costs points.`,
      ],
    },
    {
      heading: "Comparison columns",
      items: [
        "TPR 12m: one plain TPR over all classical games of the last 12 months, no floors, no virtual draws.",
        "FIDE Circuit: official points, for comparison only.",
        "Sorting by another column shows its rank and how far ATPR moves the player (▲ better under ATPR, ▼ worse).",
      ],
    },
  ];
}

interface AtprInfoModalProps {
  onClose: () => void;
  params: Params;
}

/** Short explanation of the ATPR calculation, using the current slider values. */
export function AtprInfoModal({ onClose, params }: AtprInfoModalProps) {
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
        className="flex max-h-full w-full max-w-xl flex-col overflow-hidden rounded-2xl border border-slate-700 bg-slate-900 shadow-2xl"
      >
        <div className="flex shrink-0 items-center justify-between gap-2 border-b border-slate-800 p-3 sm:p-4">
          <div className="flex items-center gap-2">
            <Calculator
              className="h-4 w-4 text-accent-400"
              aria-hidden="true"
            />
            <h2 id={titleId} className="text-base font-semibold text-slate-100">
              How ATPR works
            </h2>
          </div>
          <button
            type="button"
            onClick={onClose}
            aria-label="Close explanation"
            autoFocus
            className="inline-flex h-9 w-9 items-center justify-center rounded-lg text-slate-400 hover:bg-slate-800 hover:text-slate-50"
          >
            <X className="h-4 w-4" />
          </button>
        </div>
        <div className="min-h-0 flex-1 space-y-4 overflow-y-auto p-3 sm:p-4">
          {sections(params).map((section) => (
            <section key={section.heading} aria-label={section.heading}>
              <h3 className="mb-1 text-xs font-semibold tracking-wider text-slate-400 uppercase">
                {section.heading}
              </h3>
              <ul className="list-disc space-y-0.5 pl-5 text-xs text-slate-200">
                {section.items.map((item) => (
                  <li key={item}>{item}</li>
                ))}
              </ul>
            </section>
          ))}
          <p className="text-[11px] text-slate-400">
            Values follow the current Settings.
          </p>
        </div>
      </div>
    </div>
  );
}
