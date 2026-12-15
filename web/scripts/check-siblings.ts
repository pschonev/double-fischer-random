// Compares siblings.ts with siblings.fixture.json (written by `poe web-export` from the Python code).
// Run: npm run test:siblings (node --experimental-strip-types, no extra dependency).
import { readFileSync } from "node:fs";
import {
  chess960Setup,
  dfrcToChess960,
  membersInCodeOrder,
  operationCode,
  siblingGroupOf,
  startFen,
  symmetryType,
} from "../src/siblings.ts";

interface Fixture {
  dfrc_id: number;
  white_id: number;
  black_id: number;
  white: string;
  black: string;
  symmetry: string;
  group_id: number;
  op_code: string;
  members: number[];
  codes: [string, number][];
  fen: string;
}

const path = new URL("../src/siblings.fixture.json", import.meta.url);
const fixtures: Fixture[] = JSON.parse(readFileSync(path, "utf8"));
if (fixtures.length === 0) throw new Error("siblings.fixture.json is empty; run `uv run poe web-export`");

const failures: string[] = [];
const check = (id: number, field: string, actual: unknown, expected: unknown): void => {
  if (JSON.stringify(actual) !== JSON.stringify(expected)) {
    failures.push(`${id} ${field}: expected ${JSON.stringify(expected)}, got ${JSON.stringify(actual)}`);
  }
};

for (const f of fixtures) {
  const [white, black] = dfrcToChess960(f.dfrc_id);
  const group = siblingGroupOf(f.dfrc_id);
  check(f.dfrc_id, "white_id", white, f.white_id);
  check(f.dfrc_id, "black_id", black, f.black_id);
  check(f.dfrc_id, "white", chess960Setup(white), f.white);
  check(f.dfrc_id, "black", chess960Setup(black), f.black);
  check(f.dfrc_id, "fen", startFen(chess960Setup(white), chess960Setup(black)), f.fen);
  check(f.dfrc_id, "symmetry", symmetryType(f.dfrc_id), f.symmetry);
  check(f.dfrc_id, "group_id", group.groupId, f.group_id);
  check(f.dfrc_id, "op_code", operationCode(f.dfrc_id), f.op_code);
  check(f.dfrc_id, "members", group.members, f.members);
  check(f.dfrc_id, "codes", group.codes, f.codes);
  check(
    f.dfrc_id,
    "members in code order",
    membersInCodeOrder(group).map((m) => m.id),
    [...new Set(f.codes.map(([, id]) => id))],
  );
}

if (failures.length > 0) {
  console.error(failures.join("\n"));
  process.exit(1);
}
console.log(`siblings.ts matches Python for ${fixtures.length} ids`);
