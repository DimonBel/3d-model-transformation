# `benchmarks/` — reproducible evaluation

The measurement layer for this project: one protocol, one runner, one registry, and the evidence to
back every number that will be reported later.

**Status: tooling only.** No benchmark number is claimed in this PR. The evaluator that computes the
metrics is not implemented yet, and there is no scene to run on, so every run records
`metrics: null` with a reason. What exists is the machinery that makes a future number citable:
a frozen split rule, per-run snapshots with SHA-256, and mechanical leak checks.

- [`PROTOCOL.md`](PROTOCOL.md) — the rules: datasets, splits, every metric with its formula and tool,
  gates, threats to validity. Read this before trusting a number.
- [`run.py`](run.py) + [`lib/`](lib/) — the harness. Standard library only.
- [`datasets.json`](datasets.json) — the dataset registry (`scene_roots`, GT availability, approval
  state). No dataset is vendored.
- [`labels/README.md`](labels/README.md) — how manual labels are recorded when no ground truth exists.

## Quick start

From the repository root, with no `data/` and no install needed:

```bash
python -m benchmarks.run selfcheck      # protocol + harness checks, hermetic, ~2 s
python -m benchmarks.run discover       # which scenes are usable, and why not
python -m benchmarks.run run --iteration 1 --dry-run   # the planned matrix, nothing executed
```

Exit codes: `0` ok · `1` harness/protocol error · `2` no input data (the normal state until a scene is
supplied) · `3` invalid dataset · `4` missing evaluation dependency · `5` a gate failed · `6` a run
crashed. A crash is a result and is recorded; nothing is silently dropped.

## What one run does

1. **Split** — views sorted by filename bytes; held-out = every 8th view from index 7
   (`PROTOCOL.md` §3.1). The split is written to `output/benchmarks/splits/` with a fingerprint.
2. **Exclusion** — the held-out names go to the pipeline as `--views-file`. `cameras` must ignore
   them (SfM is not the object reconstructor); `segment`, `preprocess`, `reconstruct`, `isolate` and
   `export` must honour them.
3. **Run** — the pipeline is invoked with `--run-id`, `--views-file`, `--output` and
   `--force all`. Wall time, peak VRAM and samplers are recorded around it.
4. **Snapshot** — the declared artefacts (including `final/` and `run_manifest.json`) are copied to
   `output/benchmarks/runs/<run_id>/artifacts/` and hashed per file; one `snapshot_sha256` identifies
   the run. A result without that hash is not citable.
5. **Leak checks** — L1 reads the run's snapshot and verifies the declared per-view usage; L3 locks
   the excluded images and masks, forces the five honouring stages, and fails if any of them did not
   execute or if any read of excluded content was attempted. `leakcheck` is run-scoped: it never reads
   the live tree.
6. **Record** — `record.json` per run, plus a row in the append-only
   `output/benchmarks/history.csv`.

```bash
# after a real run (needs data/ and a working pipeline)
python -m benchmarks.run leakcheck --iteration 1 --run <run_id>
python -m benchmarks.run report --iteration 1        # assembles output/benchmarks/iter_1/bench.json
```

## Data policy

- **No downloads here, and none in CI.** `datasets.json` records where a dataset *would* live and
  whether it is approved; the harness only reads local paths.
- `data/` is read-only and absent in CI, so `run`/`prepare` exit `2` — that is the designed skip, not
  a failure. `selfcheck` never needs it.
- Any single download larger than 5 GB needs explicit approval before it happens; the registry
  carries the approval record.
- User photos, dataset archives, weights and binaries are never committed (see `.gitignore`).

## PROXY metrics

When there is no reference 3D geometry, geometry metrics cannot be computed. Anything that stands in
for them — masked PSNR/SSIM/LPIPS, silhouette IoU against human masks, rendered-mesh contamination — is
labelled **`PROXY`** in every table, JSON key and sentence. Visual similarity is not geometric
accuracy, and a protocol that lets the two be confused is worse than no protocol.

## Known limitations of this version

- **The evaluator is not implemented.** `record.json` carries `metrics: null` with a reason; no number
  is inferred from artefacts.
- **L3 needs Windows.** Exclusive byte-range locks (`msvcrt.locking`) are mandatory there. On Linux
  the check fails closed: `leakcheck` reports `UNSUPPORTED` and exits 4 instead of pretending.
- **Requirements on the pipeline** are listed in `PROTOCOL.md` §6.1. Until they exist (`--run-id`,
  `--views-file`, `run_manifest.json`, per-stage `--force`), a matrix run records
  `status=blocked` naming the missing item.
