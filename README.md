# Double Fischer Random Analysis
Analysis of asymmetric Double Fischer Random positions

## Running an analysis

Results go to `analysis/<run>/<dfrc_id>.json` (git-ignored working format); each run is described by a manifest `runs/<run>.toml` that is committed to git. Positions that already have a result (JSON or packed) are skipped, and existing results are never overwritten.

```sh
poe run-create s2-sample --config S2 --sample 100 --seed 1 --include-standard
poe run-start s2-sample --threads 12 --hash 2048   # rerun the same command to resume
poe run-status s2-sample   # includes done/total per position type
poe run-pack s2-sample     # JSON -> results/s2-sample.part-NN.*.parquet, verified by a round trip
```

After a run finishes: `poe run-pack <run>`, check the output, commit `results/`, then `poe run-pack <run> --delete-json` to remove the packed JSON files (only files identical to their packed copy are deleted). Parts are immutable: packing again only writes the new positions into the next part. The archive is packable with `poe run-pack --all --analysis-dir archive/no-castling/analysis --results-dir archive/no-castling/results`.

Sampling options of `run-create` (details in [docs/positions.md](docs/positions.md)):

```sh
poe run-create s2-siblings --config S2 --sample 50 --seed 2 --siblings    # 50 whole sibling groups
poe run-create s2-random --config S2 --sample 300 --seed 3 --strategy random --mix 0,0,100
```

- `--strategy diverse|random` (default `diverse`: coverage of setups first, then farthest from everything chosen or known)
- `--mix 25,25,50`: percent mirrored, flipped, asymmetric
- `--siblings` / `--no-siblings`: `--sample` counts sibling groups (8 positions, 4 for mirrored/flipped)
- `--candidates N` (default 20000): random candidate pool for `diverse`

## Explorer

A static page lists every analysed position with filters, scores, an embedded Lichess board and the sibling group. See [web/README.md](web/README.md).

```sh
poe web-export    # analysis/ -> web/public/data/
poe web-install   # once
poe web-dev
```
