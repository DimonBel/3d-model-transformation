# obj3d — Benchmark & Measurement Protocol

Status: **first public version; no benchmark number is claimed.** Every iteration re-runs this
document **unchanged**; if a rule must change, it changes here first, with a dated entry in §12 and
a re-run of the affected rows — never silently.

Normative sources: `docs/ARCHITECTURE.md` (output layout, stage contracts, final-artefact contract).
Section numbers such as §7 (metrics), §8 (optimisation cycle), §9 (efficiency) and §12
(acceptance criteria) refer to the project brief; they are kept so the protocol reads the way it was
designed. Where this file and the code disagree, the code wins and this file is a bug.

**Evidence labels used throughout.** No number appears in this file without one of these tags:

| Tag | Meaning |
|---|---|
| `[VERIFIED <date>]` | The command was run on the reference machine (§Appendix A) and its output read. |
| `[ESTIMATE]` | An estimate from domain knowledge or vendor figures. **Not measured.** Never quote as a result. |
| `[UNVERIFIED]` | Unknown, or asserted by someone else and unchecked. Each has the experiment that resolves it. |
| `PROXY` | A metric that stands in for geometric truth and cannot prove it. |

---

## 0. Reading order and normative files

| File | Role |
|---|---|
| `benchmarks/PROTOCOL.md` | this document — the rules |
| `benchmarks/datasets.json` | dataset registry (id → kind, root path, GT availability). Machine-readable twin of §2 |
| `benchmarks/labels/README.md` | annotation rules + schemas for manual labels (`target.json`, `identity.csv`, `gt_masks/`) |
| `benchmarks/run.py` | the only entry point: discovery, splits, harness, gates, records, leak checks (§11) |
| `benchmarks/lib/splits.py` | **normative** split implementation (§3). The prose is a description of this code |
| `benchmarks/lib/dataset.py` | registry v2 + per-kind scene discovery and layout rejection (§2.3, §3.5) |
| `benchmarks/lib/snapshot.py` | declared-artefact list, per-file SHA-256 snapshot, manifest digest (§7.3) |
| `benchmarks/lib/leak.py` | views-file, L1 usage/viewset/masks checks, exclusive-lock read check (§3.2, §3.3) |
| `benchmarks/lib/proc.py` | subprocess runner, VRAM/RAM sampling, contention verdict (§4.5) |
| `output/benchmarks/history.csv` | append-only, one row per run, never rewritten (§7) |
| `output/benchmarks/runs/<run_id>/` | **one immutable snapshot per cell**: `record.json`, `views.heldout.txt`, `artifacts/` (the flat tree, hashed), `pipeline.log` (§7.3) |
| `output/benchmarks/iter_<N>/bench.json` | raw results for iteration N (assembled from the run records) |
| `output/benchmarks/iter_<N>/bench.md` | analysis, deltas, ranked proposals (§8 workflow), written by the benchmark engineer from `bench.json` |
| `output/benchmarks/leak_check/<run_id>/` | L1/L2/L3 leak-check output (§3.3) |

---

## 1. Purpose and rules

The purpose is to answer, with numbers that another person can reproduce on this machine, one question
per iteration: *did the pipeline get better, worse, or stay the same — at object isolation, geometric
accuracy, or cost?*

### 1.1 Non-negotiable rules

1. **Same data, same conditions, same command.** An iteration is a re-run of §6's matrix with the
   pipeline at a new commit. Nothing else changes: same dataset ids, same split, same seeds, same
   profiles, same evaluation code, same machine.
2. **Never compare across a changed denominator.** A metric is comparable only if these five match:
   `dataset_id`, `split_fingerprint`, `profile`, `eval_version`, `hw_fingerprint`. The report refuses to
   compute a delta otherwise and writes `INCOMPARABLE` instead of a number. Changing any of the five
   means re-running, not reasoning.
3. **A crash is a result.** Record the stage, the exit code, the stderr tail, and the elapsed time, mark
   the row `status=crash`, and carry it in the table. Silently dropping a failed run is a protocol
   violation. A run that crashed is worse than a run that scored badly: it is unknown.
4. **Proxy ≠ geometric truth.** Any metric that is not computed against real 3D ground truth carries
   `PROXY` in its ID column in every table, every JSON key, and every sentence of prose. Rendering
   similarity rewards texture memory; it does not demonstrate shape.
5. **No number without a run.** Benchmarks are produced by `benchmarks/run.py` reading artifacts on
   disk. Hand-typed numbers, remembered numbers from another machine, and "expected" numbers are
   forbidden. `[ESTIMATE]` values in this document are labelled and never enter a results table.
6. **One variable per iteration.** Optimisations are evaluated one at a time against the frozen
   matrix; if two changes land in one commit, the run attributes the delta to the pair, and a
   subsequent A/B is required before either is accepted (spec §8 step 9).
7. **The benchmark never edits the pipeline.** I write `benchmarks/**`, `output/benchmarks/**` and
   `output/benchmarks/iter_<N>/bench*`. If a measurement needs pipeline changes (e.g. a config hash dump),
   it becomes a written requirement in §6.1, not an edit.

### 1.2 What "one run" is

A **run** = one (dataset_id, scene, method, profile) tuple executed end-to-end, or up to the stage
where it failed. A **row** in a results table = one run. A **cell** in the §6 matrix may expand into
several runs (one per scene). `run_id` is stable and human-readable:

```
i<N>__<dataset_id>__<scene>__<method>__<profile>[__rpt]
e.g. i1__dtu__scan_a__pg_masked__cpu_light      i1__scene_01__scene_01__pg_masked__cpu_light__rpt
```

The iteration is part of the id because snapshots share one directory across iterations; the `__rpt`
suffix keeps the repeatability cell from overwriting the baseline snapshot it is meant to be compared
with. `run.id` is passed to the pipeline as `--run-id` so its logs, `stats.json` and `metadata.json`
carry the same string. Runs are keyed by that id in `bench.json`, `history.csv`, the leak checks and
`output/benchmarks/runs/<run_id>/`.

### 1.3 Iteration shape (spec §8)

| Iteration | Content |
|---|---|
| 0 | this protocol; no runs |
| 1 | baseline: full §6 matrix, first real numbers, gates first evaluated on §8 thresholds |
| 2 | optimisation cycle 1: one change, same matrix, deltas vs. iter 1 |
| 3 | optimisation cycle 2, same matrix, deltas vs. the then-current default |
| 4+ | P2/P3/P4 backends added as new method columns; existing columns re-run unchanged |

---

## 2. Datasets

Two roles, and they are not interchangeable:

- **Primary — realism**: the user's photos. Tests the thing the user actually owns. Usually **no 3D
  ground truth**, so isolation metrics are `PROXY` and geometry metrics are `N/A`.
- **Secondary — accuracy**: one public object-centric dataset with GT geometry. Tests whether the mesh
  is *actually* the object. Only here can Chamfer/F-score be computed.

**No download and no install happens in iteration 0.** Any single download **> 5 GB requires the
user's explicit approval** (this repository's rules) obtained by the orchestrator before I execute it. Approval is
recorded in `benchmarks/datasets.json` (`approval: {by, date, size_gb}`) and quoted in the run record.
Below 5 GB, I still record the URL and byte size in `benchmarks/datasets.json` before fetching.

### 2.1 D1 — user scene (`data/<scene_name>/`)

| Field | Value |
|---|---|
| Status | **ABSENT** — the repository ships no photos and no `data/` tree, so every measurement command exits 2 by design (§11.3). Nothing is skipped silently and nothing is fabricated. |
| Expected layout | `data/<scene_name>/*.jpg\|*.jpeg\|*.png\|*.tif` (flat or one level of subdirectories; **no assumption on N**) |
| Access | read-only. The benchmark never writes into `data/`; derived artifacts go to `output/` |
| GT geometry | none expected → GEO metrics `N/A`; ISO/REN metrics `PROXY` |
| GT masks | none → I annotate a stratified subset by hand, see below |
| N | unknown. All rules are written for arbitrary N ≥ 4 |

**Target-object confirmation file** — `benchmarks/labels/<dataset_id>/target.json`, written by me,
confirmed by the user (via the orchestrator), never guessed:

```json
{
  "dataset_id": "scene_01",
  "description_text": "the red car parked in front of the kiosk",
  "category": "car",
  "manual_click": {"image": "IMG_0042.jpg", "x": 812, "y": 455},
  "instance_id": "A",
  "n_candidate_instances": 1,
  "correct_physical_instance": {"A": "the red hatchback on the left, plate ..."},
  "ambiguous": false,
  "confirmed_by": "user",
  "confirmed_utc": "2026-12-04T10:12:00Z",
  "alternatives_considered": []
}
```

**Ambiguity rule.** If ≥ 2 same-category instances could match the description, `ambiguous: true`,
`instance_id` stays `null`, and **the orchestrator must ask the user** before any scoring. If the user
cannot disambiguate, the run is recorded with `identity: UNSCORABLE (ambiguous target)`; it is *not*
scored as 0% and *not* scored as 100%. I never pick the instance myself.

**Manual masks for D1** (`PROXY` pseudo-GT, human-annotated):
- **Annotated set, in priority order, stop at 8 views:** (1) every held-out view (ISO-4 is computed
  there), (2) the first and last view of the sorted list, (3) every 4th view of the sorted list. With
  N = 40 this yields indices 7, 15, 23, 31, 39 + 0 + 4, 8 → 8 views. Deterministic, so the annotated
  set is reproducible and small enough that hand-labeling stays feasible.
- Format: 1-bit PNG, same basename, in `benchmarks/labels/<dataset_id>/gt_masks/`, plus
  `mask_manifest.csv` = `view,file,annotator,tool,class,area_px,occluded(bool),datetime_utc`.
- Rule: the annotator sees the image and nothing produced by the pipeline. Using a pipeline mask as a
  starting point is a protocol violation — it would make ISO-1 a self-fulfilling 1.0.
- These are **human labels, not truth**: reported as `PROXY`, with the annotator's name in the table
  caption.

### 2.2 Candidate public datasets — evaluation before selection

All figures below are `[ESTIMATE]` unless tagged. None were downloaded or size-checked in iteration 0.

| Dataset | GT geometry | Per-view object masks | Cameras | License | Download size `[ESTIMATE]` | 4 GB VRAM OK? | Verdict |
|---|---|---|---|---|---|---|---|
| **DTU MVS** (Aanæs et al., IJCV 2016) | **yes** — structured-light/laser reference point clouds + observation masks, official Chamfer protocol | **yes** — binary `mask/` per view, background already blacked | **yes** — per-scan intrinsics/extrinsics (`.mat`/`.txt`) | research/academic use, no redistribution (check the page before use) | 0.1–0.2 GB per scan; 3-scan subset ≈ 0.3–0.6 GB; full set 20–30 GB | yes with resolution capping (1600×1200 → 800×600 for MVS on 4 GB) | **PRIMARY GT — recommended** |
| **BlendedMVS** (Yao et al., 2020) | **yes** — per-scene refined `merged_mesh.ply` | no explicit masks; images are pre-blended/masked → mask GT must be derived, so ISO-1/ISO-4 become `PROXY` | yes (`cams/` + `pair.txt`) | non-commercial research | single scene ≈ 0.2 GB; low-res full set 10–25 GB | yes (low-res) | secondary GT, later |
| **Tanks and Temples** (Knapitsch et al., 2017) | **yes** — laser-scan point clouds for the Intermediate scenes | no | yes | research (registration on the site) | full ≈ 100 GB; per-scene images 0.5–3 GB | yes | later: real-scene test, object must be manually cropped → geometry GT degrades to cropped sub-cloud |
| **Common Objects in 3D** (CO3D v2, Reizenstein et al., 2021) | **no mesh** — posed images + masks only | **yes** — per-frame masks, category-typed | yes | CC-BY-NC 4.0 (per category) | full > 1 TB; one-category subset 5–50 GB | yes | **rejected as the geometry dataset** (no GT geometry); usable later for identity/mask metrics if a category download is approved |

**Decision: DTU MVS, 3 scans, first.** Rationale, in the order that matters here: it is the only
candidate that simultaneously supplies (a) real 3D ground truth, (b) per-view object masks usable as
*independent* GT for isolation, (c) calibrated cameras so camera error can be separated from shape
error, and (d) a footprint two orders of magnitude below the 5 GB approval line. BlendedMVS has GT
geometry but no mask GT, so it cannot arbitrate the isolation-vs-geometry trade-off that P1/P2 are
actually about. Tanks and Temples is a realism check, not an accuracy reference, because the target
object must be cropped by hand. CO3D has no geometry at all, so it cannot produce one Chamfer number.

**Scan selection rule (DTU).** Choose 3 scans only from those for which the official GT (`Points` /
`ObsMask`) archives exist — verified from the archive listing **before** download, never assumed from
memory `[UNVERIFIED: which scan ids have GT in the currently served archives]`. Preference order:
one scan with a dark/textureless object, one with a thin structure (fails on bad masks — informative
for P2), one "typical". Record the chosen ids and the archive listing hash in
`benchmarks/datasets.json`.

**VRAM reality check for DTU.** 4 GB is the hard ceiling `[VERIFIED 2026-12-03]`: `nvidia-smi` reports
`NVIDIA GeForce GTX 1650 SUPER, 4096 MiB, driver 621.01`. MVS at native 1600×1200 is
`[UNVERIFIED]` for 4 GB; the matrix runs DTU at a documented downscale (long side 800 px) and records
the resolution in every row, because MVS quality is resolution-dependent and a silent downscale would
make rows incomparable.

### 2.3 Dataset registry

`benchmarks/datasets.json` (v2) is the machine-readable form of this section, read by `run.py`.
`scene_roots` is the only way a scene is located — nothing is inferred from folder depth (§3.5):

```json
{"datasets": [
  {"id": "scene_01", "kind": "user",
   "scene_roots": {"scene_01": "data/scene_01"},
   "gt_geometry": false, "gt_masks": "manual_labels", "gt_cameras": false,
   "approved": true, "download_gb_estimate": 0,
   "layout_assumption": "data/<scene>/ photos + one level of subdirectories; no masks"},
  {"id": "dtu", "kind": "public",
   "scene_roots": {"scan_a": "data/_public/dtu/scan_a/images"},
   "images_dir_name": "images",
   "gt_geometry": true, "gt_masks": "native", "gt_cameras": true,
   "approved": false, "download_gb_estimate": 0.5, "approval": null,
   "layout_assumption": "scan/images/*.jpg + scan/masks/*.png + calibration (UNVERIFIED)",
   "layout_listing_hash": null}
]}
```

`approved: false`, an empty `scene_roots` or a missing directory makes `run.py` skip that scene with one
explicit line, `SKIP: <dataset>/<scene> (<reason>)` where `<reason>` is e.g. `root missing`,
`not approved (see datasets.json)`, `no scene_roots resolved yet` or the layout error from §3.5 — a
**skip is not a failure** and does not abort the iteration, but it is printed and recorded in
`bench.md`. Only when *no* scene in the matrix is usable does `run.py` exit **2** (§11.3).

---

## 3. Splits and leakage rules

### 3.1 The split (normative; implemented in `benchmarks/lib/splits.py`)

Input: the list of image filenames discovered for one scene by `benchmarks/lib/dataset.py`
(`discover_scene`), which enforces the layout rules in §3.5.

1. **Discovery is per dataset kind** (not "descend N levels"):
   - `user` — `data/<scene>/` images plus **one** level of subdirectories. Deeper nesting is a
     dataset-layout bug to report (exit 3), not something to silently include, because the sorted
     index — and therefore the split — would depend on how the folder was organised.
   - `public` — the scene root **is** the scan's `images/` directory (`<scan>/images`); masks, depth
     maps and calibration live beside it and are never discovered. A non-`images` root, a
     subdirectory inside it, a non-image file, or a mask-like image name rejects the scene (exit 3).
2. Filter to image extensions `.jpg .jpeg .png .tif .tiff .webp` (case-insensitive). OS junk
   (`Thumbs.db`, `desktop.ini`, `.DS_Store`) is recorded as ignored, never as a view.
3. Sort by **UTF-8 byte order of the filename**: `key = lambda name: name.encode("utf-8")`. Byte order,
   not locale order, so Windows/NTFS case-insensitivity and the OS locale cannot change the split.
   When images sit one level down, the "filename" is the relative path with `/` separators
   (`roomA/IMG_0001.jpg`). Ties (impossible on one filesystem, possible in a merged directory): break
   by `sha256(relpath)`.
4. Index 0…N−1 in that order.
5. **Held-out = every 8th view starting at index 7**: `held_out = {i : i % 8 == 7 and i < N}`.
   - N = 40 → indices 7, 15, 23, 31, 39 → 5 views (12.5%).
   - N = 64 → indices 7, 15, …, 63 → 8 views (12.5%).
   - N = 10 → index 7 only → 1 view (10%), flagged `LOW-N`.
   - Edge case N < 8 → `held_out = {N−1}` (the last view) and the iteration marks it `LOW-N`.
   - Edge case N < 4 → the dataset is **invalid** (`run.py` exit 3). Four images cannot support a
     hold-out plus train.
6. **Train = all other indices.** Nothing is dropped, nothing is randomly reassigned, no re-shuffle
   between iterations.
7. Write the result to `output/benchmarks/splits/<dataset_id>__<scene>.split.csv` (one file per scene,
   dataset-scoped rather than iteration-scoped, so a later iteration must reproduce the same file
   byte-for-byte): `index,filename,sha256_16,role` with `role ∈ {train, held_out}`.
8. `split_fingerprint = sha256("\n".join(f"{index}:{filename}:{role}"))` over that file's rows in
   order. It is stamped into every run record. **Two runs are only compared if this string matches.**
9. The held-out set is handed to the pipeline as a **views-file** of `image_name`s (basename,
   §3.2). Two views with the same basename make that addressing ambiguous, so the scene is rejected
   (exit 3) rather than guessed — `image_name_conflicts()` in `lib/splits.py`.

DTU detail: DTU ships fixed multi-camera rigs (49 or 64 views). The rule is applied to the views as
shipped — the split is over *files*, not over physical cameras, and the lexicographic sort makes it
deterministic for the DTU naming scheme as well. If a DTU scan's view count is 8 < N < 16, the split
still yields one held-out view and the row is flagged `LOW-N`; statistics on n = 1 are reported as the
raw value with `n=1`, never as a mean.

### 3.2 What the pipeline may use from the held-out views (the exclusion interface)

The pipeline exposes one first-class control, keyed by **`image_name` (basename)** — never by an
integer `view_id`; an id would need a second join and would collide across directories.

| Element | Contract |
|---|---|
| config key | `run.exclude_views: [<image_name>, ...]` and `run.views_file: <path>` (optional) |
| CLI | `--views-file <path>` overrides the YAML path but is still **unioned** with `run.exclude_views`; `--run-id <run_id>` |
| unit | basenames exactly as in `output/datasets/index.json.image_name`; one per line in the views-file, `#` comments, blank lines ignored; merged list is sorted and de-duplicated |
| unknown name | a name that is not in `index.json` is a hard error (pipeline exit 2) — a typo would otherwise silently un-hold-out a view |
| `cameras` | **ignores** the list and registers **all** images in `index.json`; for an excluded view it consumes an all-255 "keep everything" mask, so only that view's pixels enter SfM, no object information (§3.2 rationale below) |
| `segment`, `preprocess`, `reconstruct`, `isolate`, `export` | **honour** it: `effective_views = [v for v in index.views if v.active and v.image_name not in exclude]`, they never open an excluded view's image or mask, and they write `output/datasets/viewset.json` |
| `index.json` | **not modified** by exclusion: exclusion is a property of the downstream view set, not of the camera set |
| held-out mask rows | in `output/masks/masks.json`, an excluded view's row has `drop_reason: "held_out"`, `mask_path: null`, `mask_state: null` |
| cache keys | the resolved list is part of the input signature of the five honouring stages **only** — `cameras` must not be invalidated, or L3 cannot reuse its solution |
| reporting | `output/run_manifest.json` (below) is the primary source; `<stage>/stats.json.views_used` / `views_excluded` is the fallback |

```json
{
  "schema_version": 1,
  "run_id": "i1__scene_01__scene_01__pg_masked__cpu_light",
  "config_hash": "sha256:…",
  "views": {"total": 50, "active": 45, "excluded": ["IMG_0007.jpg", "IMG_0015.jpg"]},
  "stages": {
    "cameras":    {"views_used": ["…all 50, held-out included…"], "views_excluded": []},
    "segment":    {"views_used": ["…45…"], "views_excluded": ["IMG_0007.jpg", "IMG_0015.jpg"]},
    "preprocess": {"views_used": ["…"], "views_excluded": ["…"]},
    "reconstruct":{"views_used": ["…"], "views_excluded": ["…"]},
    "isolate":    {"views_used": ["…"], "views_excluded": ["…"]},
    "export":     {"views_used": ["…"], "views_excluded": ["…"]}
  }
}
```

Stage keys are exactly `cameras`, `segment`, `preprocess`, `reconstruct`, `isolate`, `export`.
`views_used` means "views whose pixels contributed to this stage's output".

| Allowed | Not allowed |
|---|---|
| SfM/COLMAP feature extraction and bundle adjustment on **all original images**, held-out included | Any **held-out mask** in reconstruction, MVS, texturing, isolation cleanup, or Gaussian optimisation |
| Held-out **images** for SfM only (i.e. to obtain that view's camera pose) | Held-out images as texture source, MVS input, or colour supervision |
| Held-out cameras + GT masks for **evaluation** (render, IoU, contamination) | Held-out GT masks fed back into mask generation, mask QA, or mask voting |

Rationale for allowing held-out images in SfM: the camera is shared infrastructure, and rendering a
held-out view is impossible without its pose. The evaluated quantity is the *object*, so the
reconstruction must not see the object in that view. This is the only reading of "held-out" that is
both measurable and honest, and it is recorded in every run's `notes`.

**Harness side.** `run.py` writes `output/benchmarks/runs/<run_id>/views.heldout.txt` (basenames, one
per line, comment header), passes it as `--views-file`, records its SHA-256, and records the
`image_name → split index` mapping in `record.json.views_file.name_to_split_index` for traceability. It
emits **no** integer view ids anywhere: the split CSV keeps `index` only for the split itself, and a
scene with duplicate basenames is rejected (exit 3) rather than mapped ambiguously.

```
python -m obj3d run --config configs/default.yaml --profile gpu_standard \
       --data data/scene_01 --views-file output/benchmarks/runs/<run_id>/views.heldout.txt \
       --run-id <run_id> --force all
```

### 3.3 How leakage is verified (not asserted)

Three mechanical checks; the harness implements all of them (`run.py`, `lib/leak.py`), so a claim of
"no leakage" is a recorded result rather than a promise. All are recorded in `record.json.exclusion`
and `leak_check/<run_id>/leak.json`.

**L1 — declaration (every run, read from the run's snapshot).** Compare by **basename** (paths are
normalised, and a non-basename entry is noted) against four sources, so a stage cannot claim exclusion
and then use the view in a table the harness never read. All four are read from
`output/benchmarks/runs/<run_id>/artifacts/`, **never** from the live `output/` tree : after
the next cell the flat tree holds that cell's evidence, not this run's.

1. `run_manifest.json`: `views.excluded[]` must equal the split's held-out set; each honouring stage's
   `views_used[]` must not intersect it; each honouring stage's `views_excluded[]` must equal it;
   `cameras.views_used[]` must contain it and `cameras.views_excluded[]` must be empty.
2. `datasets/viewset.json`: its resolved excluded names must equal the split's (the
   `views_file_sha256` is compared informationally — the contract does not pin the hash preimage).
3. `masks/masks.json`: every held-out view's row must exist with `drop_reason: "held_out"`,
   `mask_path: null`, `mask_state: null`.
4. Fallback when `run_manifest.json` is absent: `<stage>/stats.json.views_used` / `views_excluded`.

A run that fails L1 is `status=invalid` — not merely bad. A missing stage entry is a failure too: an
unreported stage cannot be verified, and "no data" is not "no leak". The snapshot is re-hashed before
any of this: if `snapshot_sha256` no longer matches the record, the leak check refuses to draw a
conclusion (`integrity: FAIL`).

**L3 — no-read, decisive (once per iteration).** The run's snapshot is rehydrated into a writable
working root (`leak_check/<run_id>/work/`), so the live tree is never touched and two runs cannot
interfere (R3). The excluded images and masks are locked with an exclusive Windows lock
(`msvcrt.locking`, whole file), then the **downstream** stages are re-run in that root:
`--from segment --to export` with the recorded `--views-file`, the camera solution cached from the
recorded run, and `--force segment --force preprocess --force reconstruct --force isolate
--force export`. `cameras` is deliberately **not** forced (R1): the point is to reuse the recorded SfM.

A cache hit means the check opened nothing and therefore proves nothing, so **every one of the five
stages must report that it executed**: the harness reads `<stage>/stats.json` and fails on
`skipped: true`, `status: "skipped"` / `"cached"`, or a stage that wrote no stats at all.

| Observed | Verdict |
|---|---|
| exit 0, five stages `status: "ok"`, no read signature | **PASS** |
| non-zero exit **and** a read signature (`PermissionError`, `Errno 13`, `WinError 32`, `cannot identify image file`) | **FAIL (read of excluded content)** |
| a honouring stage skipped, cached, or missing | **FAIL (a honouring stage did not execute)** |
| non-zero exit, no read signature, all stages ran | **INCONCLUSIVE** — recorded as such, never a pass |

This is stronger than deleting the held-out files and re-running, because deletion also changes the
camera solution — a confound the old check could not separate (see §12). It needs no dataset copy and
no private channel: it exercises the same `--views-file` the real run used, and it cannot be satisfied
by a cache hit.

**L2 — effectiveness control (opt-in, one extra reconstruction).** Run the same snapshot with an empty
views-file (nothing excluded) in its own working root. If the geometry is *byte-identical*, either the
excluded views cover nothing the reconstruction uses, or the key is silently ignored — both are
reported as `EXCLUSION_MAY_BE_NOOP` and require L1 + L3 clean before the row may be cited. If the
geometry differs, the exclusion path demonstrably reaches the reconstruction.

Exact commands:

```
# L1 + L3 for one recorded run (default; no extra reconstruction, no live-tree writes)
python -m benchmarks.run leakcheck --iteration 1 --run i1__scene_01__scene_01__pg_masked__cpu_light

# also run the L2 control (costs a second full reconstruction)
python -m benchmarks.run leakcheck --iteration 1 --run <run_id> --with-effectiveness
```

Exit codes: `0` pass · `5` leak or a stage that did not execute · `4` the platform cannot lock ·
`6` inconclusive. The result is written to `output/benchmarks/leak_check/<run_id>/leak.json`; the
run's snapshot is never modified.

Residual gap, stated rather than hidden: the lock proves a stage did not *open* an excluded file after
the lock was taken. A stage that copies excluded bytes during `cameras` (which may read them) and uses
the copy downstream would not be caught; nor would a read through a handle opened before the lock. That
is listed in §10 and is the reason the check is not claimed to be a proof of implementation.

### 3.4 Determinism and seeds (fixed, listed explicitly)

| Item | Value | Why |
|---|---|---|
| `PYTHONHASHSEED` | `0` | dict/set iteration order inside any Python stage |
| `random.seed`, `numpy.random.seed` | `0` | sampling, RANSAC fallbacks |
| `torch.manual_seed` / `torch.cuda.manual_seed_all` | `0` | any neural stage (P3/P4) |
| `torch.use_deterministic_algorithms(True)`, `CUBLAS_WORKSPACE_CONFIG=:4096:8` | set | cuDNN/cuBLAS nondeterminism |
| `OMP_NUM_THREADS`, `MKL_NUM_THREADS` | `4` | fixed so wall time is comparable run-to-run on 4C/8T `[VERIFIED 2026-12-03: i3-10100, 4 cores / 8 logical]` |
| Surface sampling seed (mesh → points) | `0` | contamination and Chamfer subsampling must be repeatable |
| View order | §3.1 byte order | split reproducibility |
| COLMAP | `--SiftExtraction.num_threads -1`, GPU setting fixed per profile and recorded | speed; SIFT is per-image deterministic |
| Model inference (SAM/DINO/detectors) | deterministic mode, no sampling; batch size fixed and recorded | boxes/scores can shift with batch size |
| `run.id` / `--run-id` | `i<N>__<dataset>__<scene>__<method>__<profile>[__rpt]`, unique per cell | a snapshot must be traceable to exactly one cell; the repeatability cell (9) gets `__rpt` so it cannot overwrite cell 1 |
| `run.id` and comparability | the harness `config_hash` **excludes** `run.id` but **includes** `run.exclude_views` | otherwise every cell would look like a config change; and two different view sets must never compare equal |

**Known and accepted nondeterminism.** COLMAP bundle adjustment and OpenMVS patch-match are
multithreaded floating-point reductions; results are reproducible in the *metric* sense, not bitwise.
Policy: any metric difference `≤ 1%` relative between two runs of the *same* commit is treated as
noise and reported as `≈` in tables, not as an improvement. This 1% band is the protocol's noise floor
and is re-measured in iteration 1 by running `cpu_light` twice on the same scene (the
`repeatability` row, §6).

### 3.5 Dataset layout validation (per kind)

Discovery is a validation step, not a `glob`. `benchmarks/lib/dataset.py` decides, and every rejection
is a named error (exit 3), never a silent filter — a dataset whose view list is wrong produces a
meaningless `split_fingerprint`, which is worse than a skip.

| Kind | Scene root | Accepted | Rejected |
|---|---|---|---|
| `user` | `data/<scene>/` | images in the root; images in **one** level of subdirectories | mask-like image names (`*mask*`, `*depth*`, `*seg*`, …); a subdirectory named like `masks/`/`depth/`; nesting deeper than one level; zero images |
| `public` (`gt_geometry: true`) | the scan's **`images/`** directory | image files directly inside it | a root not named `images/`; any subdirectory inside it; any non-image file (except OS junk); any mask-like image name; zero images |

- OS junk (`Thumbs.db`, `desktop.ini`, `.DS_Store`) is recorded in `record.json.split.ignored`, not
  counted as a view.
- `datasets.json` carries `scene_roots: {<scene_id>: <path>}` — one entry per scan/sequence. Nothing
  is inferred from the folder structure, because "one level down" and "two levels down" both exist in
  the wild and guessing is how masks end up in a view list.
- **DTU layout assumption (UNVERIFIED):** `data/_public/dtu/<scan>/images/*.jpg` (flat, RGB only) +
  `data/_public/dtu/<scan>/masks/*.png` + calibration in the scan root. The registry records this as
  `layout_assumption` and `layout_listing_hash: null`; both are filled from the archive listing before
  the download is approved, and the assumption is re-checked by `discover` on the real tree. Until
  then, `selfcheck` validates the assumption against a synthetic tree (§11.1), which proves the code
  enforces it — not that DTU matches it.

---

## 4. Metrics

Every metric in §7 is defined below with formula, tool, inputs, GT requirement,
direction and label. Notation: **P** = predicted (pipeline), **G** = ground truth, **N** = number of
views, `#S` = number of pixels/points in set S, `d(a,b)` = Euclidean distance, `π(T,X)` = projection of
3D point X with camera T. `↑` better when larger, `↓` better when smaller.

### 4.1 Object isolation

| ID | Metric | Formula | Tool | Inputs | GT needed | Dir | Label |
|---|---|---|---|---|---|---|---|
| **ISO-1** | Mask IoU | `IoU_v = #(P_v ∩ G_v) / #(P_v ∪ G_v)`; report mean, median, `min_v`, `n` | numpy | `output/masks/<stem>.png` (flat tree, `<stem>` = image stem) vs GT mask | yes (DTU native / human labels for D1) | ↑ | GT when DTU-native, `PROXY` otherwise |
| **ISO-2** | Dice | `Dice_v = 2·#(P_v ∩ G_v) / (#P_v + #G_v)` | numpy | same as ISO-1 | same | ↑ | as ISO-1 |
| **ISO-3** | Boundary F-score | `B(X)` = 1-px inner boundary (`skimage.segmentation.find_boundaries(mode="inner")`); `τ = ceil(0.0075·sqrt(H²+W²))` px; `Pr = #{x∈B(P): dist(x,B(G)) ≤ τ}/#B(P)`; `Re = #{x∈B(G): dist(x,B(P)) ≤ τ}/#B(G)`; `BF = 2·Pr·Re/(Pr+Re)` | scikit-image + scipy.ndimage.distance_transform_edt | masks | yes | ↑ | as ISO-1 |
| **ISO-4** | Background contamination (% surface area outside masks in most views) | sample `M = 200 000` surface points area-uniformly (`trimesh.sample.sample_surface`, seed 0). For held-out view `v`: rasterise the mesh with the eval cameras; `p` is *visible* iff its projected pixel is inside the image and is the nearest surface (z within `1e-3·diag`). `p` counts iff visible in `≥ 2` held-out views. `bad(p) = 1` iff `≥ 50%` of its visible held-out views project outside `G_v`. `contam% = 100 · Σ_{p: counted} a(p)·bad(p) / Σ_{p: counted} a(p)`, `a(p)` = area weight. Report also `coverage = #counted/M` and the view-level mean `100·#(R_v − G_v)/#R_v` where `R_v` = rendered silhouette | trimesh, numpy (custom z-buffer), Pillow | mesh `.ply`/`.glb` + eval cameras + GT masks | masks only (GT geometry not required) | ↓ | GT-mask based; `PROXY` for *geometry*, since silhouette agreement ≠ shape |
| **ISO-5** | Identity consistency (% views with the correct physical instance) | `id% = 100 · #{v : î_v = i*_v} / n_labelled`; `î_v` = instance the pipeline attributed to the target in view v (from `output/detections/identity.json`), `i*_v` from `benchmarks/labels/<ds>/identity.csv` | numpy | detections + manual labels | manual labels, **≥ 2 same-category instances in ≥ 1 view** | ↑ | GT (manual) |
| **ISO-6** | Mesh connected components | weld vertices at `ε = 1e-6·diag(bbox)`; union-find over faces; report `n_all`, `n_≥0.1%area`, `largest_area_frac` | trimesh / scipy.sparse.csgraph | mesh | none (intrinsic) | ↓ | GT-free, intrinsic |

Notes on ISO-4, because it carries the P2 story: it is the only metric that directly measures the spec's
"nothing from the surroundings may remain". It is computed on **held-out** views so it cannot be gamed
by fitting the same masks that drove the reconstruction. `coverage < 0.5` makes the number
unrepresentative and the row is flagged `LOW-COVERAGE` (a mesh with most of its surface never visible
in held-out views is itself a finding).

Notes on ISO-5: it is `N/A` when the dataset has one object per scene (DTU) — a single-object scan
cannot distinguish "found the same object" from "found the only object". D1's street/room scene is
where this metric earns its keep, and it is the *first* thing to check for the user's real task
(spec priority #1). On DTU it is reported as `N/A (single instance per scan)` in words, never as 100%.

### 4.2 Camera estimation

Inputs are the flat tree: `output/cameras/sparse/0/{cameras,images,points3D}.bin` for CAM-1/2/4,
`output/cameras/camera_models.json` + `report.json` for CAM-3/5. No `<dataset>/<scene>` level exists.

| ID | Metric | Formula | Tool | Inputs | GT needed | Dir | Label |
|---|---|---|---|---|---|---|---|
| **CAM-1** | Registered % | `100 · n_registered / N_input`; also `n_registered`, `N_input` absolute | parse COLMAP model (`images.bin/txt`) | camera model | no | ↑ | GT-free |
| **CAM-2** | Reprojection error | per image `e_i = median_{(i,j) observed} ‖x_ij − π(T_i, X_j)‖₂` px; report mean, median, p95 over images | pycolmap *or* a 20-line parser + numpy | COLMAP model | no | ↓ | GT-free |
| **CAM-3** | Intrinsics sanity | booleans, per registered image: `‖fx−fy‖/max ≤ 0.02`, `cx ∈ [0.4W, 0.6W]`, `cy ∈ [0.4H, 0.6H]`, `0.3 ≤ fx/W ≤ 3.0`; report pass count / n | numpy | camera model + image sizes | no | ↑ (pass count) | GT-free |
| **CAM-4** | Track length | mean and median `#observations` per 3D point; `p10` to expose weakly constrained points | COLMAP model | COLMAP model | no | ↑ | GT-free |
| **CAM-5** | Camera consistency vs GT | after similarity alignment of camera centres (§4.3 A1): `rot_err_i` = angle between `R_i` and `R*_i` in degrees, `ctr_err_i = ‖c_i − c*_i‖ / D_scene`; report median of both | numpy | SfM + GT cameras | yes (DTU) | ↓ | GT |

CAM-5 is deliberately separate from geometry: a mesh can look right while the cameras are wrong
(compensating errors), and that matters for P3/P4, where a wrong pose corrupts the optimisation rather
than the MVS depth.

### 4.3 Geometry (GT only)

Units: DTU reference clouds are in **mm**; report mm. For D1, everything here is `N/A` — there is no
ground truth and no proxy rescues that.

**Pre-processing (identical for every method and every iteration).**
1. Predicted cloud `P`: `M = 200 000` area-weighted surface samples from the exported textured mesh,
   seed 0. If the method outputs only points/Gaussians, sample or use up to 200 000 points.
2. GT cloud `G`: DTU reference points, restricted with the observation masks `ObsMask` to points
   actually observed by the evaluated views `[UNVERIFIED: exact ObsMask file format/naming in the
   currently served archive]`. Points that no camera could see must not count as incompleteness.
3. Outlier handling: none for the primary metric (clipping distances would flatter the mesh); outlier
   fraction is reported separately as `frac>5mm`.

**Alignment policy (stated because alignment choice can manufacture wins).**
- **A1 — similarity (primary, reported in all tables).** 7-DoF Umeyama fit (`s, R, t`) on
  nearest-neighbour correspondences, 2 iterations, trimming the 20% largest residuals. Report `s`.
  `s` near 1 is *not* expected from a gauge-free SfM run; it is reported so scale errors are visible
  and so the "real-world-consistent scale" claim (the output contract) is checkable.
- **A2 — metric/rigid (secondary).** Umeyama with `s ≡ 1`; only applicable when the method declares a
  metric result (e.g. intrinsics from GT + a metric prior). Reported as `N/A` otherwise.
- **No ICP refinement, no shape-based non-rigid fitting.** Refining against GT hides wrong topology and
  is indistinguishable from cheating. Both raw trimmed residual and aligned result are reported, so a
  reader can see how much alignment did.

| ID | Metric | Formula | Tool | GT needed | Dir | Label |
|---|---|---|---|---|---|---|
| **GEO-1** | Chamfer L1 | `CD_L1 = ½[(1/#P)Σ_{p∈P} min_{g∈G} d(p,g) + (1/#G)Σ_{g∈G} min_{p∈P} d(g,p)]` mm | scipy.spatial.cKDTree | yes | ↓ | GT |
| **GEO-2** | Chamfer L2 | `CD_L2 = ½[(1/#P)Σ min d² + (1/#G)Σ min d²]` mm²; also `RMS-CD = sqrt(CD_L2)` mm | cKDTree | yes | ↓ | GT |
| **GEO-3** | Accuracy | `Acc = (1/#P)Σ_{p} min_{g} d(p,g)` mm (prediction→GT; "are the points where they should be") | cKDTree | yes | ↓ | GT |
| **GEO-4** | Completeness | `Com = (1/#G)Σ_{g} min_{p} d(g,p)` mm (GT→prediction; "is the whole object there") | cKDTree | yes | ↓ | GT |
| **GEO-5** | F-score | `Pr(τ) = #{p: min d(p,g) ≤ τ}/#P`, `Re(τ) = #{g: min d(g,p) ≤ τ}/#G`, `F(τ) = 2PrRe/(Pr+Re)`; `τ ∈ {1%, 2%}` of the **GT bbox diagonal**, plus DTU-absolute `{0.2, 0.5, 1, 2} mm` | cKDTree | yes | ↑ | GT |
| **GEO-6** | Normal consistency | nearest-neighbour pairs; `NC = (1/#P)Σ abs(n_p · n_g)`; `flip_rate = #{n_p·n_g<0}/#P` (orientation errors) | cKDTree + trimesh normals | yes | ↑ | GT |
| **GEO-7** | Outlier fraction | `frac>5mm = #{p: min d(p,g) > 5 mm}/#P` — the contamination that survived as geometry | cKDTree | yes | ↓ | GT |

`n` is always reported: GEO numbers from a mesh with `< 5000` vertices are flagged `LOW-RES` and not
ranked against denser meshes.

### 4.4 Rendering

Fixed, stated once so it cannot drift: **800×600 px** (DTU 1600×1200 ÷ 2, aspect preserved; for D1 the
divided-down native aspect to long side 800), background **flat mid-grey `(0.5, 0.5, 0.5)`**, no
shadows, no ambient occlusion, one directional light along the camera axis (flat lighting). Metrics
computed **inside the GT mask only** (masked), so background agreement cannot inflate PSNR.

| ID | Metric | Formula | Tool | GT needed | Dir | Label |
|---|---|---|---|---|---|---|
| **REN-1** | Masked PSNR | `10·log10(1/ MSE_R)` with `MSE_R` over `G_v ∩ R_v` (rendered silhouette), 8-bit, `MAX=255` | numpy | GT masks (not GT geometry) | ↑ | `PROXY` |
| **REN-2** | Masked SSIM | `SSIM(x, y)` mean over masked region, `skimage.metrics.structural_similarity`, gaussian_weights=True, `sigma=1.5`, `use_sample_covariance=False`, `data_range=255` | scikit-image | GT masks | ↑ | `PROXY` |
| **REN-3** | Masked LPIPS | `LPIPS(x,y)` (AlexNet backbone, `linear=False`, `version=0.1` weights), computed on the masked crop padded to grey; report mean | `lpips` + torch (CPU) | GT masks | ↓ | `PROXY` |
| **REN-4** | Texture completeness | visible-triangle set `V` = union over held-out views of triangles rasterised with `≥ 4` px. A triangle is *textured* iff (a) UVs in `[0,1]` with UV area `> 1e-10`, **and** (b) the sampled texel patch has grey-level variance `> 4`, **or** vertex colours vary across its three vertices. `tex% = 100·Σ_{t∈V} area(t)·textured(t) / Σ_{t∈V} area(t)` | trimesh + Pillow | none | ↑ | GT-free |
| **REN-5** | Novel-view stability | 3 fixed synthetic viewpoints: from the sorted held-out list take `q1 = 0`, `q2 = ⌊(n−1)/2⌋`, `q3 = n−1`; for each, render at the pose and at pose `+5°` azimuth about the object centroid; `novel = mean_v SSIM(render_v, render_v')` masked | same renderer + scikit-image | none | ↑ | `PROXY` |

REN-5 is a **stability** proxy, not accuracy: it penalises view-dependent texture stretching and holes
that appear when the camera moves off the fitted views. It can be high for a wrong-but-consistent
shape — hence `PROXY`.

### 4.5 Performance

Sampler: a wrapper (`benchmarks/run.py`) spawns the pipeline as a child process and samples at
**0.5 s** in a background thread while streaming stdout to a log file.

| ID | Metric | Definition | Tool |
|---|---|---|---|
| **PERF-1** | Total wall time | `monotonic()` around the child; seconds | Python `time.monotonic` |
| **PERF-2** | Per-stage wall time | from each stage's `stats.json` timestamps + artifact mtimes; cross-check sum vs PERF-1, flag mismatch `> 10%` | pipeline `stats.json` + `run.py` |
| **PERF-3** | Peak RSS | sum of `memory_info().rss` over the **whole child process tree** (`psutil.Process.children(recursive=True)`), max over samples; MB | psutil 0.5 s |
| **PERF-4** | Peak VRAM | `nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits` at 0.5 s; report **raw peak** and **peak − idle baseline** (baseline sampled 5 s before start, ≥ 3 samples). Device-wide, so co-running processes inflate it → record `other_gpu_workloads: true/false` | nvidia-smi |
| **PERF-5** | Mean CPU % | `psutil.cpu_percent(interval=None, percpu=True)` each sample; report `100 · mean(Σ over logical CPUs) / 8` = **% of total logical capacity** (one convention only, stated in every table header), plus the per-sample max | psutil |
| **PERF-6** | Peak GPU % | `nvidia-smi utilization.gpu`, max and mean over samples | nvidia-smi |
| **PERF-7** | Output size | `Σ size` of `output/final/*`, and of all artifacts of the run; MB | os.walk |
| **PERF-8** | Disk written | Σ bytes of files created under the run dir + peak size of a sampled temp dir; also free-space delta on `D:` | os.walk + `shutil.disk_usage` |

**Machine interference is a measurement error, not a footnote.** `[VERIFIED 2026-12-03]` at probe time,
with several agent sessions live, the machine reported 15.8 GB total and only **2.8 GB free**. The probe
was therefore taken under contention, which is precisely the condition that must be excluded from
timing. Therefore: performance rows are only valid when `free_ram_at_start ≥ 8 GB` **and** no
`python`/COLMAP/OpenMVS process other than the run's own tree is alive; otherwise the row is recorded
with `contended: true` and excluded from cross-iteration timing deltas (quality metrics from that run
remain valid). `run.py` samples both conditions before the run and prints the verdict; it never
"corrects" a contended measurement.

---

## 5. Evaluation tooling (Windows-installable, CPU-first)

Constraints: Windows 10/11, GTX 1650 SUPER 4 GB (evaluation must not *need* it); the offline part
also runs on Linux (that is what CI uses). The repository pins **Python 3.12**
(`requires-python = ">=3.12,<3.14"`), so the evaluation venv comes from the same interpreter:

```
py -3.12 -m venv .venv-bench
.venv-bench\Scripts\python -m pip install -e ".[dev]"
```

The harness itself (`benchmarks/run.py`, `benchmarks/lib/**`) imports **only the standard library**,
so `python -m benchmarks.run selfcheck` runs before any install — that is exactly what CI does.
`[UNVERIFIED: that every pin below has a cp312 win_amd64 wheel — check with `pip index versions
<pkg>` before writing the lock file]`.

| Purpose | Package / tool | License | Size `[ESTIMATE]` | GPU needed? | CPU fallback |
|---|---|---|---|---|---|
| arrays, IO | `numpy`, `Pillow` | BSD-3 / MIT-CMU | 20 MB + 3 MB | no | is CPU |
| image metrics | `scikit-image` (+`scipy`, `imageio`) | BSD-3 / BSD-3 | 13 + 45 + 1 MB | no | is CPU |
| meshes, sampling, components | `trimesh` (+`networkx`, `rtree`) | MIT / BSD-3 | 1 + 3 + 2 MB | no | is CPU |
| point-cloud metrics, ICP-free alignment | `scipy.spatial.cKDTree`, custom Umeyama (20 lines) | BSD-3 | — | no | is CPU |
| mesh IO, point-cloud ops, `open3d` extras | `open3d` | MIT | 100 MB wheel | no | is CPU |
| LPIPS | `lpips` + `torch` (CPU build) + `torchvision` (AlexNet weights) | BSD-2 / BSD-3 | 1 MB + 250 MB wheel (≈1.3 GB disk) + 6 MB weights | no (CPU inference ≈1–2 s/image `[ESTIMATE]`) | is CPU |
| rendering | **primary**: `pyrender` + `pyglet` (WGL, needs a desktop session) **fallback**: Blender headless `bpy` module | MIT / GPL-2 (separate process, no linking) | 1 MB / ~1 GB `[ESTIMATE]` | OpenGL 3.3 — the 1650S does this trivially, but WGL offscreen on Windows is `[UNVERIFIED]` | **CPU/software GL**: `trimesh` rasterisation for silhouette-only metrics (ISO-4 view-level, REN-4, mesh previews); PSNR/SSIM/LPIPS need a real rasteriser |
| GLB validation | `pygltflib` structural check + `trimesh.load` round-trip; optional Khronos `gltf_validator.exe` (official binary) | MIT / Apache-2.0 | < 5 MB / 3 MB | no | is CPU |
| profiling | `psutil`, `nvidia-smi` (present) | BSD-3 | 2 MB | no | — |

Total: **≈ 2 GB installed `[ESTIMATE]`**, no single item above 5 GB, nothing requiring > 4 GB VRAM.
Torch is installed **CPU-only** (`--index-url .../whl/cpu`) so evaluation can never be blocked by the
GPU being busy with a reconstruction run.

Rules: (a) every metric has a CPU path — a GPU-only metric is not allowed in a table others must
reproduce; (b) the LPIPS AlexNet weights are vendored once at `benchmarks/weights/lpips_alexnet.pt`
after a one-time download, so evaluation runs offline (spec §10, no mandatory network); (c) the eval
stack lives in its own venv and is **not** imported by the pipeline; (d) `eval_version` = short git
blob hash of `benchmarks/` files, stamped in every record, because an eval-code change invalidates
deltas exactly like a data change does.

---

## 6. Experiment matrix for iteration 1 (baseline)

Methods that will exist in iteration 1: **M1 `pg_masked`** (COLMAP + mask-aware MVS, the P1 baseline)
and **M2 `pg_unmasked`** (identical pipeline, masks disabled in MVS/texturing — the ablation that
quantifies what masking buys). No other method exists yet; P3/P4 columns appear in later iterations
and never replace a column.

Datasets: **D1** = the user's scene (1 scene), **D2** = DTU, 3 scans. Hosts *without* a public GT
download therefore still get a full D1 column.

| # | Dataset | Method | Profile | Purpose | Rows |
|---|---|---|---|---|---|
| 1 | D1 user scene | M1 `pg_masked` | `cpu_light` | reference quality on CPU | 1 |
| 2 | D1 user scene | M1 `pg_masked` | `gpu_standard` | GPU baseline, same data | 1 |
| 3 | D1 user scene | M2 `pg_unmasked` | `cpu_light` | **ablation**: masks off (contamination) | 1 |
| 4 | D1 user scene | M2 `pg_unmasked` | `gpu_standard` | **ablation** on GPU | 1 |
| 5 | D2 DTU (×3 scans) | M1 `pg_masked` | `cpu_light` | GT geometry + GT masks | 3 |
| 6 | D2 DTU (×3 scans) | M1 `pg_masked` | `gpu_standard` | GT geometry on GPU | 3 |
| 7 | D2 DTU (×3 scans) | M2 `pg_unmasked` | `cpu_light` | **ablation** with GT geometry — the only place contamination can be split from shape error | 3 |
| 8 | D2 DTU (×3 scans) | M2 `pg_unmasked` | `gpu_standard` | **ablation** on GPU | 3 |
| 9 | D1 user scene | M1 `pg_masked` | `cpu_light` | **repeatability**: identical re-run, measures the §3.4 noise floor | 1 |
| 10 | harness | — | — | `run.py selfcheck` (split + exit-code + schema checks, no reconstruction) | 1 |

**8 measurement cells (+1 repeat +1 harness) → 16 measurement runs + the repeat and harness rows = 18
records** with both datasets present; 4 runs if only D1 exists; 12 if only D2 exists; **0 runs and
exit code 2 if neither exists**.

`gpu_high` profile: **not run. SKIPPED-BY-POLICY.** 4 GB VRAM `[VERIFIED 2026-12-03]`; the profile
targets ≥ 8–12 GB by intent and the risk is a mid-run CUDA OOM that corrupts a timing row. Revisit only
if `gpu_standard` shows peak VRAM < 2.5 GB with headroom to spare, in which case a `gpu_high` row is
added for the next iteration *and the earlier rows are not retro-edited*.

**Command template** (exact per-run shape). The harness substitutes `{config}`, `{profile}`, `{data}`,
`{views_file}`, `{run_id}`, `{output}` and appends nothing else; all substituted paths are **forward
slashes** (a template containing a backslash is rejected before it runs, because `shlex` would eat it):

```
python -m benchmarks.run run --iteration 1 --dataset dtu --scene scan_a \
       --method pg_masked --profile cpu_light
```

which expands each cell to

```
python -m obj3d run --config configs/default.yaml --profile cpu_light \
       --data data/scene_01 --views-file output/benchmarks/runs/<run_id>/views.heldout.txt \
       --run-id <run_id> --force all
```

`[UNVERIFIED]` until iteration 1: `--run-id`, `--views-file` and `run_manifest.json` do not exist yet.
Everything else — `--config`, `--profile`, `--data`, `--force` — is the documented CLI
(`docs/architecture/ARCHITECTURE.md` §6). The harness never writes `configs/**`; it records the config
path, whether it exists, and a `config_hash` it computes itself over
`{profile, method, ablation, exclude_views}` so comparability never depends on the pipeline's hashing.

### 6.1 Requirements I place on the pipeline for iteration 1

Not requests to the developer by mail — these are the interface the harness needs, listed here so the
reviewer can check them, and repeated in `output/benchmarks/iter_1/bench.md`:

1. `obj3d run` executes the chain and writes the **flat** flat output tree (§10), including
   `output/final/{object.glb,object.obj,object.mtl,object.ply,metadata.json,evaluation.json}`.
2. `run.id` settable by `--run-id`; echoed into `stats.json`, `metadata.json` and the logs.
3. `run.exclude_views` + `run.views_file` + `--views-file` honoured exactly as in §3.2 (basenames,
   unioned, sorted, unknown name → exit 2), with `output/run_manifest.json` (`views.excluded[]`,
   per-stage `views_used[]` **and** `views_excluded[]`), `output/datasets/viewset.json`, and held-out
   rows in `output/masks/masks.json` (`drop_reason: "held_out"`); `<stage>/stats.json` carries the
   same two lists as the fallback.
4. `--from STAGE` / `--to STAGE` so the harness can run only the downstream stages for leak check L3
   with a cached camera solution.
5. A `run_manifest.json` at the output root: `run_id`, `config_hash`, `views.{total,excluded}`, and
   `stages.<stage>.views_used`.
6. Each stage writes `stats.json` (`stage`, `started_at`, `finished_at`, `runtime_s`, `peak_rss_mb`,
   `peak_vram_mb`) next to its artefacts, per the architecture's flat tree.
7. Non-zero exit code + stderr on stage failure (no swallowing), resumability, and the documented
   exit-code meaning (0 ok · 2 usage/config · 3 stage failed · 4 environment · 5 needs user input).
8. Resolution and all nondeterminism settings from §3.4 recorded.
9. `run.exclude_views` must not invalidate the `cameras` cache key but must invalidate every honouring
   stage's key (§3.2); otherwise L3 cannot reuse the camera solution.

If any is missing in iteration 1, that run is `status=blocked` with the missing item named — I do not
approximate a metric from artifacts that were not designed to support it.

---

## 7. Reproducibility record

### 7.1 Per-run record (`output/benchmarks/runs/<run_id>/record.json`)

| Field | Source | Example |
|---|---|---|
| `iteration`, `run_id`, `cell` | harness | `1`, `i1__dtu__scan_a__pg_masked__cpu_light`, `{"cell":5}` |
| `dataset_id`, `scene`, `scene_root` | registry | `dtu`, `scan_a`, `data/_public/dtu/scan_a/images` |
| `method`, `ablation`, `profile` | harness | `pg_masked`, `masks_off`, `cpu_light` |
| `git_commit`, `git_dirty` | `git rev-parse HEAD`, `git status --porcelain` | `cbe3bbe`, `false` |
| `config_hash`, `config_path`, `config_path_exists` | harness (see §6) | `9f2c…`, `configs/default.yaml`, `true` |
| `eval_version` | sha256 over `benchmarks/**.py` + this file | `a71e…` |
| `split` | `{fingerprint, n_views, n_held_out, held_out[], split_path, layout, ignored[], low_n}` | `4c1e…`, `40`, `5` |
| `views_file` | `{path, sha256, n_excluded, names[], name_to_split_index{}}` — the exact exclusion payload, basenames only | `…/views.heldout.txt`, `8a1f…`, `5` |
| `exclusion` | `{unit: "image_name", source, problems[], notes[], views_file_sha256, artifacts{run_manifest, viewset{path,present,excluded[],views_file_sha256}, masks{path,present,rows}}}` — L1 over manifest + viewset + masks | `image_name`, `run_manifest.json`, `[]` |
| `command` | exact command line executed | `python -m obj3d run …` |
| `pipeline` | `{exit_code, wall_s, log_path, peak_vram_mb, idle_vram_mb, peak_vram_delta_mb, peak_rss_mb, cpu_pct_mean, gpu_pct_peak, contention, unavailable[], started_utc, finished_utc}` | |
| `contended` | §4.5 interference verdict | `false` |
| `snapshot` | `{snapshot_dir, digest, n_files, total_bytes, missing_required[], files{path:{sha256,bytes}}, not_snapshotted_bytes}` | |
| `status` | `ok` / `crash` / `skip` / `invalid` / `blocked` | `ok` |
| `fail_stage`, `error_text` | pipeline log tail (40 lines) if failed | |
| `metrics` | the §4 dict, `null` where unmeasurable | `null` until iteration 1 |
| `metrics_reason` | why the dict is empty | `iteration-1 evaluator not implemented` |
| `gates` | §8 results: structural booleans, numeric gates as `{value: null, reason}` | |

Nothing may be missing. A field that could not be determined is written as `"UNKNOWN"` with the reason,
never omitted — an omitted field looks like a zero to a later reader. **A record without
`snapshot.digest` is invalid** and its row is not citable (§8 G12).

### 7.2 `output/benchmarks/history.csv` (append-only, never rewritten)

One header line, then one line per run per iteration. Append with `open("a", newline="")`; the file is
never sorted, deduplicated or regenerated. Missing values are empty fields (not `0`, not `NaN`).

```
iteration,run_id,timestamp_utc,git_commit,git_dirty,config_hash,eval_version,profile,method,ablation,
dataset_id,scene,split_fingerprint,n_views,n_held_out,seed,hw_fingerprint,status,fail_stage,
contended,pipeline_exit_code,views_file_sha256,snapshot_sha256,snapshot_dir,registered_pct,
reproj_mean_px,reproj_median_px,track_len_mean,intrinsics_pass_frac,mask_iou_mean,mask_iou_min,
dice_mean,boundary_f,contam_pct,contam_coverage,identity_pct,mesh_components,
mesh_components_ge_0p1pct,chamfer_l1_mm,chamfer_l2_mm,rms_cd_mm,accuracy_mm,completeness_mm,
fscore_1pct,fscore_2pct,normal_consistency,psnr_masked,ssim_masked,lpips_masked,texture_pct,
novel_ssim,runtime_s_total,peak_rss_mb,peak_vram_mb,peak_vram_delta_mb,cpu_pct_mean,gpu_pct_peak,
out_mb,gates_passed,notes
```

(60 columns, single header line; the file exists with **zero data rows** — no numbers yet, and
`run.py init-history` is the only writer of the header. `init-history --force` rewrites the header only
when the file has 0 data rows; with ≥ 1 row it refuses, because history is append-only.) Every metric
column may be empty; emptiness plus `notes` is the honest representation of "not measurable here".
`gates_passed` is `n/m`. `snapshot_sha256` is the digest of the run's artefact manifest (§7.3);
`snapshot_dir` locates it; `views_file_sha256` proves which exclusion payload produced the run. A row
with an empty `snapshot_sha256` is a schema violation, not a run.

**Filing caveat:** `.gitignore` excludes `output/`, so this evidence file is machine-local. History
that exists only on one disk is not reproducible for a reader. Flagged as open item 6 (§Appendix B) for
the orchestrator: either force-add it (`git add -f output/benchmarks/history.csv`) or mirror it to a
committed path — I do not unilaterally change a team-level ignore rule.

### 7.3 Artifact layout, snapshots and reset between cells

```
output/                                  # the pipeline's flat tree (§10, normative)
  datasets/ detections/ masks/ cameras/ pointclouds/ reconstructions/<backend>/ final/
  run_manifest.json                      # run_id + per-stage views_used (§3.2)
output/benchmarks/
  history.csv                            append-only, all iterations
  splits/<dataset_id>__<scene>.split.csv  the split (§3.1), dataset-scoped, reproducible
  runs/<run_id>/
    record.json                          §7.1
    views.heldout.txt                    the exact --views-file payload (sha256 in the record)
    pipeline.log                         combined stdout+stderr of the pipeline process
    artifacts/                           snapshot of the declared flat artefacts, incl.
                                         run_manifest.json, datasets/viewset.json, final/
  leak_check/<run_id>/leak.json          L1/L2/L3 (§3.3)
  leak_check/<run_id>/work/              rehydrated snapshot used by L3 — never the live tree (R3)
  iter_1/bench.json                      assembled from the run records by `run.py report`
  iter_1/bench.md  iter_1/viz/           analysis + bottleneck evidence, authored by the benchmark engineer
```

**Snapshot rule (per cell, mandatory).** After the pipeline exits, `run.py` copies the declared
artefacts from the flat tree into `runs/<run_id>/artifacts/` and hashes every file:

| Copied | Not copied (size recorded in `snapshot.not_snapshotted_bytes`) |
|---|---|
| `run_manifest.json`, `datasets/*.json` (incl. `viewset.json`), `detections/*.json` + contact sheets, `masks/*.png` + `masks.json`, `cameras/*.json` + `cameras/sparse/*/*.bin`, `pointclouds/*.ply` + `*.json`, `reconstructions/*/{run.json,*.ply,*.obj,*.mtl,textures/*}`, `final/*` | `cameras/colmap.db`, `cameras/logs`, `reconstructions/*/work/**`, `masks/segmented/**`, `datasets/images_undistorted/**`, `datasets/masks_undistorted/**`, `logs/**`, `.cache/**` |

`snapshot.digest = sha256` over the sorted `relpath:sha256` lines — one reproducible number per run,
stored in `record.json` and in `history.csv.snapshot_sha256`. Before the leak check draws any
conclusion the snapshot is re-hashed and compared to that digest: a mismatch is `integrity: FAIL`.

`missing_required` makes the cell `status=invalid`. The required set is the **frozen final-artefact
contract** (§10 / ARCHITECTURE §2.2), not just the GLB :
`run_manifest.json`, `datasets/{manifest,index,viewset}.json`, `detections/identity.json`,
`masks/masks.json`, `cameras/{camera_models,report}.json`,
`final/{object.glb,object.obj,object.mtl,object.ply,metadata.json,evaluation.json}` **and at least one
`final/object_texture*.png`**. A run whose OBJ writer failed silently is therefore `invalid`, not
`ok` with a GLB-only output. Snapshots are never overwritten unless `--overwrite-snapshot` is given
explicitly, because a silently replaced snapshot is indistinguishable from a fabricated result.

**Reset between cells (no deletion, no user data touched).** The harness never deletes pipeline output
and never writes inside `data/`. Isolation comes from three rules: (a) every cell has a unique
`run_id`, so its snapshot directory cannot collide with another cell's; (b) the pipeline is invoked
with `--force all`, which is the documented invalidation mechanism, so a cell cannot silently reuse the
previous cell's artefacts; (c) the snapshot is copied *before* the next cell starts. If a run needs to
be repeated, `--overwrite-snapshot` replaces exactly that one `runs/<run_id>/` directory; a stale flat
tree left behind by a crashed cell is overwritten by the next `--force all`, and the crash record with
its log tail stays on disk (§1.1 rule 3).

`viz/` holds the 2–3 rendered images/masks that evidence the bottleneck claim (§8 of the task): e.g.
held-out render vs. GT image, silhouette overlay, and a contamination heat map on the mesh, always with
the run_id and view name in the filename.

---

## 8. Pass/fail gates

Gates for the **P1 baseline** (iteration 1). Justification is required for each threshold, and where I
cannot justify a number honestly, the gate is "define the baseline, then guard the delta" instead of
inventing a threshold.

| Gate | Threshold | Kind | Justification | On failure |
|---|---|---|---|---|
| G1 registered | `≥ 80%` of input views | hard | Below ~4/5 the camera network is fragmented; MVS needs overlap, and a gap that large usually means the SfM stage, not the object, is the problem. Chosen from photogrammetry practice, not measured here `[ESTIMATE-as-policy]` | block reconstruction row, report `CAM` metrics only |
| G2 mask IoU | `≥ 0.75` mean where labels exist | hard | Human-vs-model mask agreement on a clearly bordered object is typically 0.85+; 0.75 leaves room for genuine occlusion while still excluding masks that grab the background. Also `mask_iou_min ≥ 0.5` on held-out views, so one catastrophic view fails the gate | isolation may not be claimed; P2 investigation |
| G3 background contamination | `≤ 5%` of surface area (ISO-4) | hard | 5% of surface area is the point where ground/wall fragments become visible in a render at 800×600 and contradict the reference outputs (the output contract: no floor, no wall). Stated as policy | not "isolated" per spec §12; P2 priority |
| G4 mesh components | `≤ 3` with `≥ 0.1%` area | hard | The reference `castle.glb` legitimately has 3 meshes `[VERIFIED 2026-12-03: examples/reference_outputs/README.md]`; more than 3 means floaters, not structure | P2 cleanup |
| G5 final-artefact contract | all of `final/{object.glb,object.obj,object.mtl,object.ply,metadata.json,evaluation.json}` plus ≥ 1 `final/object_texture*.png` present in the snapshot; `trimesh.load` succeeds; ≥ 1 mesh; bbox non-degenerate (`diag > 0`); every file `> 0` bytes | hard | §10 + ARCHITECTURE §2.2 define six files, and AGENTS §2 says "opens in Blender or any glTF viewer" — a GLB alone does not satisfy "GLB **or** OBJ export works" when the OBJ triplet is silently missing  | export bug, P1 blocker; row `invalid` |
| G5b metadata coherence | `units.output_up_axis` is `Y` **only if** `up.applied is true`; `isolation.visibility` is not `none`/mask-vote-only | hard | R6: a file that claims Y-up but kept the world frame is a false statement a consumer will act on. R4: mask-vote-only isolation is the F4 failure mode (a wall behind the object survives), declared forbidden by the contract | report the exact field pair; P1 analysis must not cite the row |
| G6 texture coverage | `texture_pct ≥ 80%` of visible area | soft | Untextured visible surface is the most common P1 failure; 80% tolerates occlusion slivers and seam margins | report; P2/P3 texture work |
| G7 runtime `cpu_light` | `≤ 60 min` for a 40-view scene, `≤ 90 min` for 80 | soft | A baseline that cannot be iterated on within a working session is not a baseline; ~1 min/view on 4C/8T `[ESTIMATE]` | optimisation candidate #1 |
| G8 runtime `gpu_standard` | `≤ 30 min` for 40 views | soft | GPU exists to cut this; if it does not, the profile is misconfigured | investigate profile |
| G9 peak RAM | `≤ 12 GB` (`< 76%` of 15.8 GB `[VERIFIED 2026-12-03]`) | hard | Leaves ~3.8 GB for OS + viewers; exceeding it invites swapping, which silently doubles wall time and corrupts PERF rows | crash risk; treat as blocker |
| G10 peak VRAM | `≤ 3500 MB` of 4096 (`peak_vram_delta_mb`) | hard | Driver + display already consume a few hundred MB; the remaining headroom prevents a mid-run OOM after 40 min of work | downscale / reduce patch size |
| G11 disk written | `≤ 20 GB` per run | hard | 880 GB free `[VERIFIED 2026-12-03]` but intermediate depth maps at 1600×1200 across 64 views grows fast; 20 GB keeps 40+ runs on disk | clean intermediate policy |
| G12 declared artefacts + snapshot | every required artefact present in `runs/<run_id>/artifacts/`, `snapshot_sha256` non-empty and matching the manifest, resolution declared and identical across compared runs | hard | a result without a snapshot hash can be overwritten by the next cell and is therefore not attributable to this cell. A silent downscale makes every delta meaningless | row `INVALID`, not citable |
| G13 no leakage | L1 passes every run (read from the run snapshot); L3 passes with all five honouring stages proven to have executed (or L3 `INCONCLUSIVE` + L1 clean + L2 `DIFFERS`) once per iteration | hard | Without it ISO-4 and REN-* are self-graded; a skipped stage means L3 executed nothing (R1), and a live-tree read means it judged another run's evidence (R3) | row `INVALID` |
| G14 geometry (DTU) | **iteration 1 defines the reference.** From iteration 2: `chamfer_l1_mm` must not regress `> 5%` relative, and `fscore_1pct` not `> 0.03` absolute | soft→hard | No baseline exists yet, so a threshold would be invented. First measurement sets the bar; subsequent iterations must not lose ground. `5%` / `0.03` are the acceptance band for "no regression" | reject the change (spec §8 step 9) |
| G15 identity | `≥ 90%` of labelled views, **only where ISO-5 is scored** | hard | Spec priority #1 is identifying *the same physical object*; 9/10 views correct leaves the pipeline one bad vote from reconstructing a different instance (spec §2 example: a specific red car) | P1 blocker, before any geometry work |

Aggregate verdict per run: `PASS` iff all hard gates pass; `PASS(soft-warn)` if only soft gates fail;
`FAIL` otherwise. Gates are computed by `run.py` from `metrics.json` + `record.json` — never typed.

---

## 9. §12 checklist → evidence

Each row names the artifact that proves the checkbox and the command that produces it. Commands are
`[UNVERIFIED]` where they depend on the developer's CLI (`obj3d` does not exist in iteration 0
`[VERIFIED 2026-12-03: src/ absent]`); the *artifact* column is the contract.

| §12 checkbox | Proving artifact (flat tree + per-run snapshot) | Producing command (`python -m benchmarks.run …`; `*` = flag added in iteration 1) |
|---|---|---|
| Local photographs can be loaded | `output/datasets/manifest.json` with per-image width/height/EXIF + `n_images`; snapshot `artifacts/datasets/manifest.json` | `python -m obj3d ingest --config configs/default.yaml --profile cpu_light --data data/scene_01` |
| The user can specify one target object | `benchmarks/labels/<ds>/target.json` (confirmed_by=user) + `output/detections/selection.json` + the `run_id`/`config_hash` echo in `record.json` | `python -m benchmarks.run prepare --iteration N` (exit 3 if `target.json` is absent or ambiguous) |
| The same physical object is identified across views | `output/detections/identity.json` + ISO-5 against `benchmarks/labels/<ds>/identity.csv` | `python -m obj3d detect …` then `python -m benchmarks.run run --iteration N --dataset <ds>` |
| Object masks are generated | `output/masks/<stem>.png` + ISO-1/2/3 table | `python -m obj3d segment …` |
| Camera poses are estimated | `output/cameras/{camera_models.json,report.json,sparse/0/*.bin}` + CAM-1…4 | `python -m obj3d cameras …` |
| At least one complete object reconstruction pipeline works | a `record.json` with `status=ok` for a cell whose snapshot contains ingest→export artefacts and `final/object.glb` | `python -m benchmarks.run run --iteration 1 --dataset <ds> --scene <s> --method pg_masked --profile cpu_light` |
| The final geometry represents the target object, not the scene | GEO-1…7 on DTU (**GT**) **and** ISO-4 + `iter_1/viz/iso/contamination_*.png` on D1 | `python -m benchmarks.run report --iteration N` (geo + iso sections) |
| Background contamination is evaluated | `metrics.contam_pct`, `contam_coverage` in `history.csv` (with `snapshot_sha256`) and the ISO-4 heat map | same as above |
| A usable textured mesh is generated | REN-4 `texture_pct` + G6 + `final/object.obj`/`.mtl`/`object_texture_0.png` in the snapshot | `python -m benchmarks.run report --iteration N` (ren section) |
| GLB or OBJ export works | G5 result + per-file SHA-256 in `record.json.snapshot.files` | `python -m obj3d export …` then `python -m benchmarks.run report --iteration N` (gate table) |
| The output is saved locally | every `record.json.snapshot.files[*]` path under `output/`, non-zero sizes; no network in `pipeline.log` | `python -m benchmarks.run run --iteration N` (snapshot step) |
| Benchmarks are reproducible | `history.csv` header + ≥ 2 rows with identical `split_fingerprint`/`config_hash`, the repeatability delta (§6 cell 9), and §3.3 leak check recorded | `python -m benchmarks.run run --iteration N --cell 9`, `… leakcheck --iteration N --run <id>` |
| Alternative methods have been investigated and compared | `bench.md` comparison table with ≥ 2 method columns on the same split, plus `docs/research/methods_comparison.md` as the survey (B's artifact, not evidence of comparison) | `python -m benchmarks.run report --iteration N` |
| At least two optimisation cycles completed where feasible | iterations 2 and 3 `bench.md` each with deltas vs. the previous, decision recorded in `STATUS.md` | `python -m benchmarks.run report --iteration 3` (deltas vs. 2 require identical comparability keys) |
| Tests and documentation are provided | `tests/` run log + this protocol + `docs/architecture/` | `python -m pytest -q` (developer's), `python -m benchmarks.run selfcheck` (mine) |

---

## 10. Threats to validity

What these numbers cannot prove, and what I do about each.

1. **Visual similarity is not geometric accuracy.** Masked PSNR/SSIM/LPIPS (REN-1…3) are computed from
   a *rendered textured mesh*. A mesh whose shape is wrong but whose texture is projected from the
   right views can score well, because the renderer only shows surfaces the fitted views already saw.
   Mitigation: REN-* is never reported alone; a method is not preferred on REN-* if GEO-* got worse;
   REN-* is always labelled `PROXY`; the iteration-1 table shows GEO and REN side by side.
2. **Held-out PSNR rewards texture memory over shape.** With held-out views only 12.5% of the set and
   SfM using all images, camera poses for held-out views are *known*, so the render can be near-perfect
   photometrically while the back of the object is missing. Mitigation: completeness (GEO-4) and
   texture completeness (REN-4) are reported next to PSNR; a high-PSNR/low-completeness row is flagged
   `HOLLOW` in `bench.md`.
3. **MVS geometry is biased by the masks that produced it.** Mask-aware MVS clips the surface at the
   silhouette, so the reconstructed boundary tends to agree with the mask *by construction*. ISO-4 on
   held-out views is therefore the only honest contamination number, and ISO-1 on the masks used
   during reconstruction is reported only as a sanity check, clearly labelled "in-sample".
4. **COLMAP scale is arbitrary; DTU GT is in mm.** A similarity alignment (A1) with a free scale can
   absorb a scale error, so a mesh can be "accurate" while its real-world size is wrong — directly at
   odds with the output contract ("real-world-consistent scale"). Mitigation: report `s` from A1, report A2
   (rigid) separately, and require `s` to be in `bench.md` for every DTU row.
5. **Chamfer distance is a bag-of-points metric.** It is blind to topology, thin-structure errors
   (which it punishes heavily — a missing handle can dominate), and inside/outside confusion.
   Normal consistency (GEO-6) and mesh component count (ISO-6) are reported with it; neither is a
   substitute for a visual check, and a visual check is not a substitute for either.
6. **Evaluation rendering is a second source of error.** Resampling the mesh, UV seams, bilinear
   filtering, and background choice all shift PSNR/SSIM (magnitude `[ESTIMATE]`: tenths of a dB, SSIM
   ~0.01). Mitigation: resolution (800×600), grey background, lighting, renderer and its version are
   pinned in `eval_version` and in `bench.md`'s header; a renderer change forces a full re-run, not a
   delta.
7. **Manual labels are mine, and I know the pipeline's output.** Expectation bias on GT masks and
   identity labels is real. Mitigation: annotate before seeing any pipeline output for that iteration
   where possible; record `annotator` + `datetime_utc`; label the result `PROXY`; never reuse pipeline
   masks; have the reviewer spot-check ≥ 3 annotated views.
8. **Timing on this machine is fragile.** 4C/8T CPU, 4 GB VRAM shared with the display, and other
   agent sessions running concurrently `[VERIFIED 2026-12-03: 15.8 GB total, 2.8 GB free at probe]`.
   Peak VRAM is device-wide, so a co-running process inflates it. Mitigation: §4.5 idle checks,
   `contended: true` rows excluded from timing deltas, and timing reported as median of the run plus
   `stats.json` per-stage numbers rather than a single total.
9. **Non-determinism of the reconstruction stack (COLMAP/OpenMVS, CUDA reductions).** Same input, same
   commit → small metric differences; the 1% band (§3.4) is a policy, and the repeatability row (§6
   row 9) measures it once per iteration so the band is evidence, not assumption. If the measured band
   exceeds 1%, the band widens and gates G14/G15 are re-read against it.
10. **Small n.** D1 is one scene; DTU is three scans; held-out views are 4–8 per scene. No confidence
    interval is meaningful at these n. Mitigation: report `n` everywhere, use per-view min/max to show
    spread instead of a fake standard error, and refuse to call a ranking from a difference smaller
    than the measured noise band.
11. **Selection bias across iterations.** Methods that fail early (crash, OOM) are absent from later
    tables unless the crash row is carried forward. Mitigation: §1.1 rule 3 — a crash row stays in the
    table for all later iterations until it is retried successfully.
12. **A proxy can be optimised.** Any metric used as a target degrades as a measure — e.g. eroding the
    predicted masks so fewer pixels fall outside the GT masks (lifts ISO-1/ISO-4 without improving
    isolation), or over-smoothing the mesh to lower Chamfer while destroying real detail. Mitigation:
    ISO-4 is always reported with `contam_coverage` and REN-4/REN-5 alongside; a mesh below 5 000
    vertices is `LOW-RES` and cannot win on GEO-1 alone; the reviewer checks for metric-gaming in the
    diff (spec §8 step 8).
13. **Exclusion is verified externally, so some reads are invisible.** L1 proves what each stage
    *declared*; L3 proves that no honouring stage *opened* an excluded file after the lock was taken
    (the OS refuses the read) and that all five stages actually executed rather than hitting a cache.
    A stage that copies excluded bytes during `cameras` (which may read them) and uses the copy
    downstream, or that holds a handle opened before the lock, would pass both. Nothing outside the
    process can distinguish that from correct behaviour; the mitigation is the L1 declaration plus
    reviewer inspection of the stage code, and the residual gap is stated here rather than papered over.
14. **A snapshot is evidence of what was produced, not of what it means.** `snapshot_sha256` proves two
    runs produced byte-identical artefacts; it cannot prove the artefact is a good object. Gates G1–G15
    carry that, and G14 deliberately has no invented threshold until iteration 1 measures one.

---

## 11. `benchmarks/run.py` contract

### 11.1 Subcommands

Entry point: `python -m benchmarks.run <command>` (or `python benchmarks/run.py <command>`). Global
flags: `--registry PATH` (default `benchmarks/datasets.json`) and `--output-root PATH` (default
`<repo>/output`), so `selfcheck` can drive hermetic fixtures instead of real data.

| Command | Behaviour |
|---|---|
| `discover` | one line per (dataset, scene): id, kind, present?, approved?, n images, and the exact reason it is not usable. Rewrites nothing. |
| `selfcheck` | hermetic, no data needed. Cases (all must pass for `SELFCHECK OK`): normative split for N = 4/7/8/40/64; too-few-views raises; fingerprint order-independence + pinned digest; duplicate `image_name` detection; `history.csv` header; registry schema; **DTU layout** (images discovered, `masks/` never, `Thumbs.db` ignored, stray non-image rejected, mask-like PNG rejected, non-`images/` root rejected); user layout (one level ok, `masks/` dir rejected); views-file content+sha; **exclusive lock actually denies a child-process read**; snapshot manifest/digest/exclusions/overwrite guard; **no data → exit 2** for `prepare` and `run`; template parses and carries `--views-file/--run-id/--force`; backslash guard; **end-to-end stub-pipeline run** (unique run ids, snapshot with `final/`, history row with a 64-hex `snapshot_sha256`, no `<dataset>/<scene>` namespace, and a deliberately leaky stub rejected by L1); label schemas. |
| `prepare --iteration N` | validate every registered scene (§3.5), write the split CSV per scene, and block (exit 3) when a `user` dataset has no confirmed `target.json`. |
| `run --iteration N [--dataset … --scene … --method … --profile … --cell K] [--dry-run] [--overwrite-snapshot] [--pipeline-cmd TEMPLATE]` | execute the §6 matrix. Per cell: validate + split, write `views.heldout.txt`, spawn the pipeline with `--run-id/--views-file/--force all`, sample resources, run L1, snapshot + hash, evaluate structural gates, write `record.json`, append `history.csv`. `--cell` runs a single cell. |
| `leakcheck --iteration N --run <run_id> [--with-effectiveness]` | Run-scoped: re-hashes the run's snapshot, then L1 reads **only** `runs/<run_id>/artifacts/`; L3 rehydrates that snapshot into `leak_check/<run_id>/work/`, forces the five honouring stages (never `cameras`) and **requires each of them to have executed**; L2 when `--with-effectiveness`. Writes `leak_check/<run_id>/leak.json`; exit 5 on a leak, on a failed L1/integrity, or on a stage that did not execute; 4 when the platform cannot lock; 6 when the downstream run failed without a read signature (inconclusive — never a pass). |
| `report --iteration N [--delta-from M]` | assemble `iter_<N>/bench.json` from the run records, including the five comparability keys and `incomparable_keys`. It refuses to present a delta when those differ. `bench.md` is authored by the benchmark engineer from that JSON — the harness does not write prose about numbers it did not compute. |

### 11.2 Guarantees

- Never writes outside `output/benchmarks/**` (and its own temp dir); never inside `data/`.
- Never modifies `configs/**`, `src/**`, `docs/**`.
- Never deletes pipeline output or user data (§7.3).
- Reads no network. If LPIPS weights or a dataset are missing, it says so and skips.
- Every printed number comes from a file it just wrote or read.
- `--dry-run` prints the §6 plan (per-cell run ids, view counts, snapshot paths) and executes nothing;
  it exits 0 even with no data, because a plan is not a measurement. A real `run` without data exits 2.

### 11.3 Exit codes

| Code | Meaning |
|---|---|
| 0 | every scheduled run finished and all hard gates passed |
| 1 | protocol/internal error (a bug in the harness — not a result) |
| **2** | **no input data**: no dataset in the matrix is present and approved. Prints `SKIP: no datasets available (data/ absent or unapproved); nothing measured` |
| 3 | a dataset is invalid (N < 4 images, missing `target.json`, ambiguous target without user confirmation) |
| 4 | a required evaluation dependency is missing (pip package, renderer, weights) — prints the exact `pip` line and where to vendor weights |
| 5 | a run finished but a hard gate failed (results are valid; the pipeline is not yet acceptable) |
| 6 | a run crashed — recorded with stage + error text; remaining runs still execute |

Precedence when several apply: `2 → 4 → 3 → 6 → 5 → 0`.

**Iteration 0 status `[VERIFIED 2026-12-03]`: `selfcheck` prints `SELFCHECK OK` (14 case groups,
including the exclusive-lock probe and the stub-pipeline end-to-end run); `discover` lists 7 scenes,
0 usable; `run --dry-run` prints 17 planned runs and `would execute 0 measurement runs`; `run` and
`prepare` without data print `SKIP: no datasets available …` and exit **2**. That is the designed
behaviour, not a failure of the benchmark.**

---

## 12. Change log (append-only)

| Date | Change | Re-run required |
|---|---|---|
| 2026-12-03 | Protocol and harness published: protocol, runner, registry, leak checks, snapshots. | — |
| 2026-12-03 | L3 hardened: the five honouring stages are forced and must report that they executed (a cache hit is now a failure), and every check reads the run's snapshot instead of the live tree. | none (no numbers existed) |

Design reasons behind the current rules, in one place, because they are easy to undo by accident:

- **Deletion is not a leak check.** Removing held-out images also changes the camera solution, which
  is legitimately allowed to see them. Locking them (L3) leaves the camera solution intact, so a read
  attempt fails for the right reason.
- **A cache hit proves nothing.** If the downstream stages do not execute, the check opened no file
  and its PASS is vacuous — hence the per-stage `skipped` assertion.
- **Evidence must be per run.** The pipeline writes one flat tree; after the next cell it holds that
  cell's files. Snapshots plus `snapshot_sha256` are what make a row citable.
- **A snapshot hash is not a quality claim.** It proves which artefacts produced a row, not that the
  row is good; §8 gates carry that.

Rules for amending: append a row here, name the affected metric IDs, and re-run every row whose
number would have been produced under the old rule. Numbers from before the change are not
comparable and are marked as such in `output/benchmarks/iter_<N>/bench.md`.

## Appendix A — reference machine and what was verified

Measurements in this protocol were taken on one reference machine. They are context, not
requirements; reproduce them on yours before trusting a timing number.

| Fact | Value |
|---|---|
| OS | Windows 10 Pro, build 19045 |
| CPU | Intel Core i3-10100 @ 3.60 GHz, 4 cores / 8 logical |
| RAM | 15.8 GB total (2.8 GB free at probe time — other work was running) |
| GPU / VRAM | NVIDIA GeForce GTX 1650 SUPER, 4096 MiB, driver 621.01 |
| Disk | about 880 GB free |
| Python | 3.12.10 (the repository's pinned interpreter) |
| COLMAP / OpenMVS / ffmpeg / Blender / cmake | absent — no external tool is assumed to exist |

Harness behaviour verified on that machine (`python -m benchmarks.run ...`):

| Check | Result |
|---|---|
| `selfcheck` | `SELFCHECK OK` — split rules, DTU layout, user layout, views-file, exclusive lock, snapshot + tamper detection, final-artefact contract, no-data exit 2, template flags, stub-pipeline end-to-end |
| `run` / `prepare` with no `data/` | `SKIP: no datasets available (data/ absent or unapproved); nothing measured`, exit **2** |
| `run --iteration 1 --dry-run` | 17 planned run ids (16 measurement + 1 repeat), `would execute 0 measurement runs`, exit 0 |
| L3 positive (stub) | `verdict=PASS`; `cameras` reused and the five honouring stages executed |
| L3 negative (stub reporting cache hits) | exit **5**, `verdict='FAIL (a honouring stage did not execute)'` |
| L3 read-attempt (stub opening a locked held-out image) | exit **5**, `verdict='FAIL (read of excluded content)'` |
| Run scoping | a second cell overwrites the live tree; `leakcheck --run <first>` still reads its own snapshot and L1 passes |
| Exclusive lock | a child process reading a locked file gets `PermissionError`; after unlock the same read returns the bytes |
**Platform note.** L3's exclusive lock is a Windows feature (`msvcrt.locking` byte-range locks are
mandatory there). On Linux the harness fails closed: `leakcheck` reports `UNSUPPORTED` and exits 4
rather than pretending to lock. CI runs the selfcheck on both operating systems.

## Appendix B — what blocks real measurements

This PR ships tooling only: **no benchmark number is claimed.** These are the inputs a measurement
needs.

| # | Needs | Who | Blocks |
|---|---|---|---|
| 1 | `data/<scene>/` photos + the target-object description (and the instance, when more than one matches) | project owner | every user-scene row |
| 2 | Approval to download the DTU subset, 3 scans about 0.3–0.6 GB `[ESTIMATE]` (under the 5 GB line, so a recorded URL suffices); then fill `scene_roots` + `layout_listing_hash` from the archive listing | project owner | every DTU / geometry row |
| 3 | The pipeline's benchmark interface (§6.1): `--run-id`, `--views-file`, `--from/--to`, `run_manifest.json`, `datasets/viewset.json`, held-out rows in `masks/masks.json`, and per-stage `--force` that really re-executes | pipeline implementation | every row, and L3's ability to prove anything |
| 4 | A renderer decision (pyrender-WGL vs. Blender headless) validated on Windows | benchmark engineer | REN-1...3, REN-5, ISO-4 view-level |
| 5 | cp312 wheels for `open3d`/`torch`/`lpips` confirmed; `psutil` for PERF-3/5 (absent — those columns stay empty, not estimated) | benchmark engineer | §5 install, PERF-3/PERF-5 |
| 6 | Where benchmark evidence lives: `output/` is gitignored, so decide whether `history.csv`, `runs/` and `leak_check/` are force-added or mirrored to a committed path | project owner | "benchmarks are reproducible" as evidence in the repo |
