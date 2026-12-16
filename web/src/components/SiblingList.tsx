import { formatScore } from "../format";
import { membersInCodeOrder, operationName, siblingGroupOf } from "../siblings";
import type { Position } from "../types";

interface SiblingListProps {
  currentId: number;
  byId: Map<number, Position>;
  /** False while only the first page is loaded: scores of other siblings are not known yet. */
  complete: boolean;
  onSelect: (id: number) => void;
}

export function SiblingList({ currentId, byId, complete, onSelect }: SiblingListProps) {
  const group = siblingGroupOf(currentId);
  return (
    <section aria-label="Siblings" className="space-y-1.5">
      <h3 className="text-[11px] font-semibold tracking-wider text-slate-400 uppercase">
        Siblings · group {group.groupId}
      </h3>
      <ul className="grid grid-cols-4 gap-1.5">
        {membersInCodeOrder(group).map(({ id, code }) => {
          const current = id === currentId;
          const analysed = byId.get(id);
          return (
            <li key={id}>
              <button
                type="button"
                title={operationName(code)}
                aria-current={current}
                onClick={() => onSelect(id)}
                className={`w-full rounded-md border px-1.5 py-1 text-left text-[11px] leading-tight ${
                  current
                    ? "border-accent-500 bg-accent-500/20"
                    : "border-slate-700 hover:border-accent-500 hover:bg-slate-800"
                }`}
              >
                <span className="block font-mono text-slate-300">{code}</span>
                <span className="block font-semibold text-slate-100 tabular-nums">{id}</span>
                <span className="block text-slate-400 tabular-nums">{analysed ? formatScore(analysed.playability) : complete ? "—" : "…"}</span>
              </button>
            </li>
          );
        })}
      </ul>
    </section>
  );
}
