# Double Fischer Random Analysis
Analysis of asymmetric Double Fischer Random positions

## Running an analysis

Results go to `analysis/<run>/<dfrc_id>.json`; each run is described by a manifest `runs/<run>.toml` that is committed to git. Positions that already have a result are skipped, and existing results are never overwritten.

```sh
poe run-create s2-pilot --config S2 --sample 100 --seed 1 --include-standard
poe run-start s2-pilot --threads 12 --hash 2048   # rerun the same command to resume
poe run-status s2-pilot   # includes done/total per position type
```

Sampling options of `run-create` (details in [docs/positions.md](docs/positions.md)):

```sh
poe run-create s2-siblings --config S2 --sample 50 --seed 2 --siblings    # 50 whole sibling groups
poe run-create s2-random --config S2 --sample 300 --seed 3 --strategy random --mix 0,0,100
```

- `--strategy diverse|random` (default `diverse`: coverage of setups first, then farthest from everything chosen or known)
- `--mix 25,25,50`: percent mirrored, flipped, asymmetric
- `--siblings` / `--no-siblings`: `--sample` counts sibling groups (8 positions, 4 for mirrored/flipped)
- `--candidates N` (default 20000): random candidate pool for `diverse`
