# DFRC sharpness viewer

Browse analysis trees and compare sharpness variants with live-tunable parameters.

The Overview tab lists all positions with root eval, old (`count_v1`) and new sharpness (the new variant is selectable, default `playable_lines`) and the resulting playability (with a scatter plot comparing old and new), and can switch to histograms of these metrics over the whole data set. Each column has playability scaling controls (`shape`, `good`, `cap`) that rescale raw sharpness into a 0..1 sharp score, which is combined with balance by a harmonic mean. The "Pass cutoffs" inputs (min balance, min New sharp score) mark each position pass or fail in the table, and the standard position (518/518), when analysed, is shown as a reference card and highlighted in the table, scatter and histograms so the cutoffs can be set to its values.

Run from the repo root:

```sh
uv sync --group web
uv run python -m dfrc_analysis.web
```

In a second terminal:

```sh
cd frontend
npm install
npm run dev
```

The UI runs on `http://127.0.0.1:47321` and opens automatically; Vite proxies `/api` to the backend on `http://127.0.0.1:47322`. The ports are set in `vite.config.ts` and `src/dfrc_analysis/web/__main__.py`.
