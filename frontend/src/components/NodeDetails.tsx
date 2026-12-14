import type { MetricInfo, TreeNodeDTO } from "../api";
import { formatEval, formatMetric } from "../utils/format";
import { sanSequence } from "../utils/tree";
import type { IndexedNode } from "../utils/tree";
import Board from "./Board";

interface Props {
  selected: IndexedNode;
  path: TreeNodeDTO[];
  metrics: MetricInfo[];
  legacy: boolean;
  onSelect: (id: number) => void;
}

const SIBLING_KEYS = ["chooser_score", "gap", "reach", "choice_prob", "regret"] as const;

function pathText(selected: TreeNodeDTO, path: TreeNodeDTO[]): string {
  if (selected.depth === 0) return "start position";
  return sanSequence(path) ?? "unknown";
}

export default function NodeDetails({ selected, path, metrics, legacy, onSelect }: Props) {
  const { node, parent } = selected;
  const siblings = parent?.children ?? [];
  const infoOf = (key: string) => metrics.find((m) => m.key === key);
  const siblingKeys = SIBLING_KEYS.filter((key) => siblings.some((s) => key in s.metrics));
  const moveHeader = legacy ? "best reply" : "move";

  return (
    <div className="space-y-3 p-3">
      <h2 className="font-semibold">
        Node {node.id} <span className="font-normal text-muted">depth {node.depth}</span>
      </h2>
      <Board fen={node.fen} />
      <dl className="grid grid-cols-[auto_1fr] gap-x-3 gap-y-1">
        <dt className="text-muted">Path</dt>
        <dd className="font-mono break-words">{pathText(node, path)}</dd>
        {legacy ? (
          <>
            <dt className="text-muted">Best reply</dt>
            <dd className="font-mono">{node.label}</dd>
          </>
        ) : (
          <>
            <dt className="text-muted">Move</dt>
            <dd className="font-mono">{node.san ?? node.label}</dd>
          </>
        )}
        <dt className="text-muted">Eval</dt>
        <dd className="font-mono">{formatEval(node.eval_cp, node.mate)} (white POV)</dd>
        <dt className="text-muted">To move</dt>
        <dd>{node.white_to_move ? "white" : "black"}</dd>
        <dt className="text-muted">Legal moves</dt>
        <dd>{node.legal_moves ?? "unknown"}</dd>
      </dl>

      <section aria-label="Node metrics">
        <h3 className="mb-1 font-semibold">Metrics</h3>
        <table className="w-full">
          <tbody>
            {metrics.map((m) => (
              <tr key={m.key} className="border-t border-line" title={m.description}>
                <th scope="row" className="cell font-normal text-muted">
                  {m.label}
                </th>
                <td className="cell text-right font-mono tabular-nums">{formatMetric(m.kind, node.metrics[m.key])}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </section>

      <section aria-label="Siblings">
        <h3 className="mb-1 font-semibold">Siblings</h3>
        {parent === null ? (
          <p className="text-muted">Root has no siblings.</p>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-xs">
              <thead>
                <tr className="text-muted">
                  <th className="cell">{moveHeader}</th>
                  <th className="cell">eval</th>
                  {siblingKeys.map((key) => (
                    <th key={key} className="cell" title={infoOf(key)?.description}>
                      {infoOf(key)?.label ?? key}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {siblings.map((s) => (
                  <tr
                    key={s.id}
                    tabIndex={0}
                    aria-current={s.id === node.id}
                    onClick={() => onSelect(s.id)}
                    onKeyDown={(e) => {
                      if (e.key === "Enter") onSelect(s.id);
                    }}
                    className={`cursor-pointer border-t border-line hover:bg-soft ${
                      s.id === node.id ? "bg-soft font-semibold" : ""
                    }`}
                  >
                    <td className="cell font-mono">{s.san ?? s.label}</td>
                    <td className="cell font-mono">{formatEval(s.eval_cp, s.mate)}</td>
                    {siblingKeys.map((key) => (
                      <td key={key} className="cell font-mono tabular-nums">
                        {formatMetric(infoOf(key)?.kind ?? "scalar", s.metrics[key])}
                      </td>
                    ))}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </section>
    </div>
  );
}
