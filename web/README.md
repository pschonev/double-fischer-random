# DFRC explorer

Static React page (Vite, TypeScript, Tailwind 4, `@tanstack/react-table` v9) listing every analysed DFRC position with filters, scores, an embedded Lichess board and the sibling group. No backend: the data is exported once from `analysis/`. Plan: [../docs/explorer-plan.md](../docs/explorer-plan.md).

## Run

From the repository root:

```sh
uv run poe web-export    # analysis/ -> web/public/data/{positions,first-page,meta}.json and web/src/{siblings,scores}.fixture.json
uv run poe web-install   # npm install, once
uv run poe web-dev       # dev server
uv run poe web-build     # type check, sibling parity check, production build into web/dist
```

Run `web-export` again whenever new results exist. `web/public/data/` is generated and git-ignored; the deploy workflow creates it.

## Layout

- `src/siblings.ts`: TypeScript port of `positions/siblings.py` (ids, setups, symmetry type, sibling group, operation codes). `npm run test:siblings` (part of `npm run build`) compares it with `src/siblings.fixture.json`, which the exporter writes from the Python code.
- `src/data.ts`: loads `meta.json` and `first-page.json` first, then `positions.json`, and derives the full rows (ids, symmetry, sibling group, scores) in the browser.
- `src/scores.ts`: TypeScript port of balance, total sharpness and playability. `npm run test:scores` (part of `npm run build`) compares it with `src/scores.fixture.json`, which the exporter writes.
- `src/utils/urlState.ts`: the shareable URL (`?id=518&sym=flipped&sort=-playability&page=2`).
- `src/components/`: table with column filters, detail panel with Lichess embed, sibling list, glossary.

## Open point

Whether the Lichess embed honours Chess960 castling rights for these positions has to be checked in a browser. "Open on Lichess" (`lichess.org/analysis/chess960/<fen>`) always works.
