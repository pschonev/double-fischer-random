import { Star } from "lucide-react";
import type { Symmetry } from "../siblings";

export const STANDARD_ID = 518;

export function SymmetryBadge({ symmetry }: { symmetry: Symmetry }) {
  return (
    <span className="inline-block rounded border border-slate-600 px-1.5 py-0.5 text-[10px] leading-none font-semibold tracking-wide text-slate-400 uppercase">
      {symmetry}
    </span>
  );
}

export function StandardMark() {
  return (
    <span title="The standard chess position (DFRC id 518), the reference for all scores" className="inline-flex align-middle">
      <Star className="h-3.5 w-3.5 fill-accent-500 text-accent-500" aria-label="standard position" />
    </span>
  );
}
