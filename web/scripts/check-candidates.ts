// Compares web/src/candidates/scoring.ts with the expected values pinned in tests/fixtures/candidates_parity.json
// (the Python side asserts the same numbers in tests/test_candidates_scoring.py).
// Run: npm run test:candidates (node --experimental-strip-types, no extra dependency).
import { readFileSync } from "node:fs";
import { DEFAULT_PARAMS, pooledTpr, scorePlayer } from "../src/candidates/scoring.ts";
import type { Params, PerformanceRecord } from "../src/candidates/types.ts";

interface Case {
  name: string;
  params: Record<string, number | boolean>;
  performances: PerformanceRecord[];
  expected: {
    score: number;
    baseline_slots: number;
    avg_opposition: number;
    counted: string[];
    dropped: Record<string, string>;
  };
}

interface TprCase {
  name: string;
  params: Record<string, number | boolean>;
  performances: PerformanceRecord[];
  expected_tpr_12m: number | null;
}

interface Fixture {
  window_end: string;
  cases: Case[];
  tpr_cases: TprCase[];
}

const TOLERANCE = 0.01;

const PARAM_KEYS: Record<string, keyof Params> = {
  window_months: "windowMonths",
  tail_months: "tailMonths",
  k: "k",
  d: "d",
  anchor: "anchor",
  max_old: "maxOld",
  min_open: "minOpen",
  open_floor: "openFloor",
  closed_floor: "closedFloor",
  alpha: "alpha",
  min_games: "minGames",
  baseline: "baseline",
  include_team: "includeTeam",
};

const path = new URL("../../tests/fixtures/candidates_parity.json", import.meta.url);
const fixture: Fixture = JSON.parse(readFileSync(path, "utf8"));
if (fixture.cases.length === 0 || fixture.tpr_cases.length === 0) throw new Error("candidates_parity.json has no cases");

function paramsOf(raw: Record<string, number | boolean>): Params {
  const params: Record<string, number | boolean> = { ...DEFAULT_PARAMS };
  for (const [key, value] of Object.entries(raw)) {
    const target = PARAM_KEYS[key];
    if (target === undefined) throw new Error(`unknown parity param: ${key}`);
    params[target] = value;
  }
  return params as unknown as Params;
}

const failures: string[] = [];
const check = (name: string, field: string, actual: unknown, expected: unknown): void => {
  if (JSON.stringify(actual) !== JSON.stringify(expected)) {
    failures.push(`${name} ${field}: expected ${JSON.stringify(expected)}, got ${JSON.stringify(actual)}`);
  }
};
const checkNear = (name: string, field: string, actual: number | null, expected: number): void => {
  if (actual === null || Math.abs(actual - expected) > TOLERANCE) {
    failures.push(`${name} ${field}: expected ${expected} +- ${TOLERANCE}, got ${actual}`);
  }
};

for (const c of fixture.cases) {
  const result = scorePlayer(c.performances, fixture.window_end, paramsOf(c.params));
  checkNear(c.name, "score", result.score, c.expected.score);
  checkNear(c.name, "avg_opposition", result.avgOpposition, c.expected.avg_opposition);
  check(c.name, "baseline_slots", result.baselineSlots, c.expected.baseline_slots);
  check(c.name, "counted", result.counted.map((e) => e.perf.tournament_id).sort(), [...c.expected.counted].sort());
  check(
    c.name,
    "dropped",
    Object.fromEntries(result.dropped.map((e) => [e.perf.tournament_id, e.status]).sort()),
    Object.fromEntries(Object.entries(c.expected.dropped).sort()),
  );
}

for (const c of fixture.tpr_cases) {
  const actual = pooledTpr(c.performances, fixture.window_end, paramsOf(c.params));
  if (c.expected_tpr_12m === null) check(c.name, "tpr_12m", actual, null);
  else checkNear(c.name, "tpr_12m", actual, c.expected_tpr_12m);
}

if (failures.length > 0) {
  console.error(failures.join("\n"));
  process.exit(1);
}
console.log(`scoring.ts matches the parity fixture for ${fixture.cases.length} score cases and ${fixture.tpr_cases.length} TPR cases`);
