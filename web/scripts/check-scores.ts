// Compares scores.ts with scores.fixture.json (written by `poe web-export` from the Python code).
// Run: npm run test:scores (node --experimental-strip-types, no extra dependency).
import { readFileSync } from "node:fs";
import { rowScores } from "../src/scores.ts";
import type { ScoreDefinition } from "../src/types.ts";

const TOLERANCE = 1e-9;

interface Case {
  cp: number | null;
  mate: number | null;
  sw: number | null;
  sb: number | null;
  balance: number | null;
  sharp_total: number | null;
  playability: number | null;
}

interface Fixture {
  score: ScoreDefinition;
  cases: Case[];
}

const path = new URL("../src/scores.fixture.json", import.meta.url);
const fixture: Fixture = JSON.parse(readFileSync(path, "utf8"));
if (fixture.cases.length === 0) throw new Error("scores.fixture.json is empty; run `uv run poe web-export`");

const failures: string[] = [];
const check = (label: string, field: string, actual: number | null, expected: number | null): void => {
  const same =
    actual === null || expected === null ? actual === expected : Math.abs(actual - expected) <= TOLERANCE;
  if (!same) failures.push(`${label} ${field}: expected ${expected}, got ${actual}`);
};

for (const c of fixture.cases) {
  const label = `cp=${c.cp} mate=${c.mate} sw=${c.sw} sb=${c.sb}`;
  const actual = rowScores(c.cp, c.mate, c.sw, c.sb, fixture.score);
  check(label, "balance", actual.balance, c.balance);
  check(label, "sharp_total", actual.sharpTotal, c.sharp_total);
  check(label, "playability", actual.playability, c.playability);
}

if (failures.length > 0) {
  console.error(failures.join("\n"));
  process.exit(1);
}
console.log(`scores.ts matches Python for ${fixture.cases.length} cases`);
