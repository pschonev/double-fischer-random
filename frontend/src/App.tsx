import { useEffect, useMemo, useState } from "react";
import {
  fetchAnalysis,
  fetchPositions,
  fetchVariants,
  messageOf,
  resolveParams,
} from "./api";
import type {
  AnalysisResponse,
  CompareColumnRequest,
  ParamValue,
  Params,
  PositionSummary,
  Scaling,
  VariantInfo,
} from "./api";
import CompareView, { MAX_COLUMNS } from "./components/CompareView";
import NodeDetails from "./components/NodeDetails";
import OverviewView from "./components/OverviewView";
import PositionList from "./components/PositionList";
import TreeView from "./components/TreeView";
import VariantPanel from "./components/VariantPanel";
import { indexTree, pathTo } from "./utils/tree";
import { defaultNewScaling, readUrlState, writeUrlState } from "./utils/urlState";
import type { Tab } from "./utils/urlState";

const DEBOUNCE_MS = 250;
const DEFAULT_COLOR_BY = "score_white";
const TABS: readonly { id: Tab; label: string }[] = [
  { id: "tree", label: "Tree" },
  { id: "compare", label: "Compare" },
  { id: "overview", label: "Overview" },
];

function firstUsableKey(positions: PositionSummary[]): string | null {
  return (positions.find((p) => p.status !== "root_only") ?? positions[0])?.key ?? null;
}

const initialUrlState = readUrlState();

export default function App() {
  const [tab, setTab] = useState<Tab>(initialUrlState.tab);
  const [positions, setPositions] = useState<PositionSummary[] | null>(null);
  const [positionsError, setPositionsError] = useState<string | null>(null);
  const [variants, setVariants] = useState<VariantInfo[] | null>(null);
  const [variantsError, setVariantsError] = useState<string | null>(null);
  const [hideRootOnly, setHideRootOnly] = useState(true);
  const [key, setKey] = useState<string | null>(initialUrlState.key);
  const [variantName, setVariantName] = useState<string | null>(initialUrlState.variant);
  const [params, setParams] = useState<Params>(initialUrlState.params);
  const [colorBy, setColorBy] = useState(initialUrlState.colorBy ?? DEFAULT_COLOR_BY);
  const [selectedId, setSelectedId] = useState(0);
  const [analysis, setAnalysis] = useState<AnalysisResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [analysisError, setAnalysisError] = useState<string | null>(null);
  const [compareColumns, setCompareColumns] = useState<CompareColumnRequest[]>([]);
  const [oldParams, setOldParams] = useState<Params>(initialUrlState.oldParams);
  const [newParams, setNewParams] = useState<Params>(initialUrlState.newParams);
  const [newVariant, setNewVariant] = useState<string | null>(initialUrlState.newVariant);
  const [oldScaling, setOldScaling] = useState<Scaling>(initialUrlState.oldScaling);
  const [newScaling, setNewScaling] = useState<Scaling>(initialUrlState.newScaling);
  const [balanceThreshold, setBalanceThreshold] = useState(initialUrlState.balanceThreshold);
  const [minBalance, setMinBalance] = useState(initialUrlState.minBalance);
  const [minScore, setMinScore] = useState(initialUrlState.minScore);

  useEffect(() => {
    const controller = new AbortController();
    fetchPositions(controller.signal)
      .then((list) => {
        setPositions(list);
        setKey((current) => (current !== null && list.some((p) => p.key === current) ? current : firstUsableKey(list)));
      })
      .catch((e: unknown) => {
        if (!controller.signal.aborted) setPositionsError(messageOf(e));
      });
    return () => controller.abort();
  }, []);

  useEffect(() => {
    const controller = new AbortController();
    fetchVariants(controller.signal)
      .then((list) => {
        setVariants(list);
        setVariantName((current) =>
          current !== null && list.some((v) => v.name === current) ? current : (list[0]?.name ?? null),
        );
      })
      .catch((e: unknown) => {
        if (!controller.signal.aborted) setVariantsError(messageOf(e));
      });
    return () => controller.abort();
  }, []);

  const variantInfo = useMemo(
    () => variants?.find((v) => v.name === variantName) ?? null,
    [variants, variantName],
  );
  const effective = useMemo(
    () => (variantInfo === null ? null : resolveParams(variantInfo.params, params)),
    [variantInfo, params],
  );

  useEffect(() => {
    if (key === null || variantInfo === null || effective === null) return;
    const controller = new AbortController();
    setLoading(true);
    setAnalysisError(null);
    const timer = setTimeout(() => {
      fetchAnalysis(key, variantInfo.name, effective, controller.signal)
        .then((result) => {
          if (controller.signal.aborted) return;
          setAnalysis(result);
          setLoading(false);
        })
        .catch((e: unknown) => {
          if (controller.signal.aborted) return;
          setAnalysisError(messageOf(e));
          setLoading(false);
        });
    }, DEBOUNCE_MS);
    return () => {
      clearTimeout(timer);
      controller.abort();
    };
  }, [key, variantInfo, effective]);

  useEffect(() => {
    writeUrlState({
      tab,
      key,
      variant: variantName,
      params,
      colorBy,
      oldParams,
      newParams,
      newVariant,
      oldScaling,
      newScaling,
      balanceThreshold,
      minBalance,
      minScore,
    });
  }, [
    tab,
    key,
    variantName,
    params,
    colorBy,
    oldParams,
    newParams,
    newVariant,
    oldScaling,
    newScaling,
    balanceThreshold,
    minBalance,
    minScore,
  ]);

  const current = analysis !== null && analysis.position.key === key ? analysis : null;
  const index = useMemo(() => (current === null ? null : indexTree(current.tree)), [current]);
  const selected = index?.get(selectedId) ?? index?.get(0) ?? null;
  const path = useMemo(
    () => (index === null || selected === null ? [] : pathTo(index, selected.node.id)),
    [index, selected],
  );
  const pathIds = useMemo(() => new Set(path.map((n) => n.id)), [path]);
  const activeColorBy = current?.metrics.some((m) => m.key === colorBy) === true ? colorBy : DEFAULT_COLOR_BY;

  const selectPosition = (next: string) => {
    setKey(next);
    setSelectedId(0);
  };

  const selectVariant = (name: string) => {
    setVariantName(name);
    setParams({});
  };

  const setParam = (name: string, value: ParamValue) => {
    setParams({ ...effective, [name]: value });
  };

  const addColumn = () => {
    if (variantInfo === null || effective === null || compareColumns.length >= MAX_COLUMNS) return;
    const column: CompareColumnRequest = { variant: variantInfo.name, params: effective };
    const duplicate = compareColumns.some((c) => JSON.stringify(c) === JSON.stringify(column));
    if (duplicate) return;
    setCompareColumns([...compareColumns, column]);
  };

  const removeColumn = (i: number) => {
    setCompareColumns(compareColumns.filter((_, j) => j !== i));
  };

  const openFromCompare = (positionKey: string, column: CompareColumnRequest) => {
    selectPosition(positionKey);
    setVariantName(column.variant);
    setParams(column.params);
    setTab("tree");
  };

  const selectNewVariant = (name: string) => {
    setNewVariant(name);
    setNewParams({});
    setNewScaling(defaultNewScaling(name));
  };

  const openFromOverview = (positionKey: string, variant: string) => {
    selectPosition(positionKey);
    setVariantName(variant);
    setParams(newParams);
    setTab("tree");
  };

  const treePane = (() => {
    if (current !== null) {
      return (
        <TreeView
          root={current.tree}
          position={current.position}
          metrics={current.metrics}
          colorBy={activeColorBy}
          selectedId={selected?.node.id ?? 0}
          pathIds={pathIds}
          onSelect={setSelectedId}
        />
      );
    }
    if (analysisError !== null) {
      return (
        <p role="alert" className="p-4 text-danger">
          {analysisError}
        </p>
      );
    }
    return <p className="p-4 text-muted">{loading ? "Loading analysis…" : "Select a position."}</p>;
  })();

  return (
    <div className="flex h-screen flex-col">
      <header className="flex items-center gap-6 border-b border-line bg-panel px-4 py-2">
        <h1 className="text-base font-semibold">DFRC sharpness viewer</h1>
        <div role="tablist" aria-label="Views" className="flex gap-1">
          {TABS.map((t) => (
            <button
              key={t.id}
              type="button"
              role="tab"
              aria-selected={tab === t.id}
              className={`btn ${tab === t.id ? "bg-soft font-semibold" : ""}`}
              onClick={() => setTab(t.id)}
            >
              {t.label}
            </button>
          ))}
        </div>
      </header>
      <main className="min-h-0 flex-1">
        {tab === "tree" ? (
          <div className="grid h-full grid-cols-[19rem_minmax(0,1fr)_23rem]">
            <div className="space-y-3 overflow-y-auto border-r border-line p-3">
              <PositionList
                positions={positions}
                error={positionsError}
                selectedKey={key}
                hideRootOnly={hideRootOnly}
                onHideRootOnly={setHideRootOnly}
                onSelect={selectPosition}
              />
              <VariantPanel
                variants={variants}
                error={variantsError}
                variantName={variantName}
                params={effective}
                result={current}
                loading={loading}
                analysisError={analysisError}
                colorBy={activeColorBy}
                onVariant={selectVariant}
                onParam={setParam}
                onReset={() => setParams({})}
                onColorBy={setColorBy}
              />
            </div>
            <div className="min-h-0 min-w-0 overflow-hidden">{treePane}</div>
            <div className="overflow-y-auto border-l border-line bg-panel">
              {current !== null && selected !== null ? (
                <NodeDetails
                  selected={selected}
                  path={path}
                  metrics={current.metrics}
                  legacy={!current.position.moves_known}
                  onSelect={setSelectedId}
                />
              ) : (
                <p className="p-3 text-muted">No node selected.</p>
              )}
            </div>
          </div>
        ) : tab === "compare" ? (
          <CompareView
            columns={compareColumns}
            canAdd={variantInfo !== null && effective !== null}
            onAdd={addColumn}
            onRemove={removeColumn}
            onOpen={openFromCompare}
          />
        ) : (
          <OverviewView
            variants={variants}
            variantsError={variantsError}
            oldParams={oldParams}
            newParams={newParams}
            newVariant={newVariant}
            oldScaling={oldScaling}
            newScaling={newScaling}
            balanceThreshold={balanceThreshold}
            minBalance={minBalance}
            minScore={minScore}
            onMinBalance={setMinBalance}
            onMinScore={setMinScore}
            onOldParams={setOldParams}
            onNewParams={setNewParams}
            onNewVariant={selectNewVariant}
            onOldScaling={setOldScaling}
            onNewScaling={setNewScaling}
            onBalanceThreshold={setBalanceThreshold}
            onOpen={openFromOverview}
          />
        )}
      </main>
    </div>
  );
}
