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

## Running a remote worker

Step-by-step guide for non-developers (own computer with or without Docker, Oracle Cloud, Google Cloud, Hetzner): [docs/worker-guide.md](docs/worker-guide.md).

A worker claims one chunk of a run (slice `n` of the manifest's ids, `chunk_size` positions), analyses it, packs it into `results/<run>.chunk-NNNN.{nodes,pv,positions}.parquet`, opens a pull request and repeats until no chunk is open. A validation Action checks and squash-merges the PR. Design: [docs/roadmap.md](docs/roadmap.md#remote-analysis-workers).

Token: a fine-grained personal access token for this repository only, with `Contents: read and write` and `Pull requests: read and write`, and a short expiry. Nothing else is needed.

```sh
docker run --rm -e GITHUB_TOKEN=... -e REPO=<owner>/double-fischer-random -e RUN=s2-small-all \
    -e THREADS=8 -e HASH_MB=2048 ghcr.io/<owner>/dfrc-worker
```

- `RUN` and `GITHUB_TOKEN` are required; `REPO` defaults to this repository when the image was built by the workflow. `THREADS` defaults to all cores. The manifest is read from `main` on GitHub, so a new run needs no new image. The image must be public (GHCR package visibility) to be pulled without login.
- Restarting is safe. A crashed worker's claim is deleted by the hourly cleanup Action after it stops sending heartbeats (60 minutes by default).
- The image is built for linux/amd64 and linux/arm64 and pins the matching Stockfish 19 build per platform (sha256 in the `Dockerfile`).
- Without Docker: `GITHUB_TOKEN=... REPO=<owner>/<repo> poe run-work s2-small-all --threads 8` (Stockfish on PATH).
- Without GitHub: `poe run-work s2-small-all --local DIR` reads `runs/<run>.toml`, keeps claims under `DIR/claims/` and copies finished chunks to `DIR/results/` (several workers can share `DIR`).
- `poe run-status <run>` also lists claimed chunks when `GITHUB_TOKEN` and `REPO` are set.

Repository setup: protect `main` with a branch protection rule that requires a pull request and the `validate` status check, so a leaked worker token cannot push to `main` directly (the merge job uses the workflow's own token). Allow squash merging in the repository settings. Merges made with the workflow token do not trigger other workflows (for example the web deploy); run them manually if needed.

## Explorer

A static page lists every analysed position with filters, scores, an embedded Lichess board and the sibling group. See [web/README.md](web/README.md).

```sh
poe web-export    # analysis/ -> web/public/data/
poe web-install   # once
poe web-dev
```
