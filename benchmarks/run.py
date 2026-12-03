#!/usr/bin/env python3
"""obj3d benchmark harness. See benchmarks/PROTOCOL.md.

Entry point: `python -m benchmarks.run <command>` or `python benchmarks/run.py <command>`.

Held-out exclusion is exercised through the pipeline interface
(`run.exclude_views` / `--views-file` / `--run-id` / `--from --to`), every cell is snapshotted with
per-file SHA-256, and no `<dataset>/<scene>` path appears anywhere — the pipeline writes the flat
output tree (`docs/ARCHITECTURE.md` §2.1) and the harness owns isolation under `output/benchmarks/runs/<run_id>/`.

Still not implemented (iteration 1): metric evaluation. A record with `metrics: null` and a reason is
the honest representation; this harness never invents a number.

Exit codes (precedence 2 -> 4 -> 3 -> 6 -> 5 -> 0):
  0 ok | 1 harness/protocol error | 2 no input data | 3 invalid dataset
  4 missing evaluation dependency | 5 hard gate failed | 6 a run crashed
"""

from __future__ import annotations

import argparse
import csv
import os
import hashlib
import json
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from benchmarks.lib import dataset as ds  # noqa: E402
from benchmarks.lib import leak, proc, snapshot  # noqa: E402
from benchmarks.lib import finalcheck  # noqa: E402
from benchmarks.lib.splits import (  # noqa: E402
    IMAGE_EXTS,
    InvalidDataset,
    fingerprint,
    held_out_names,
    image_name,
    image_name_conflicts,
    split_names,
    split_rows_to_csv,
)

BENCH = REPO / "benchmarks"
DEFAULT_REGISTRY = BENCH / "datasets.json"
LABELS = BENCH / "labels"
EXIT_OK, EXIT_INTERNAL, EXIT_NO_DATA, EXIT_INVALID_DATASET = 0, 1, 2, 3
EXIT_MISSING_DEP, EXIT_GATE_FAILED, EXIT_CRASH = 4, 5, 6

#: Default pipeline invocation (PROTOCOL.md §6). Placeholders are substituted per cell.
#: `--output` is mandatory: the harness snapshots `--output-root`, so a pipeline writing elsewhere would
#: be measured from a tree it never wrote (review nit (a)).
DEFAULT_TEMPLATE = (
    "python -m obj3d run --config {config} --profile {profile} --data {data} "
    "--output {output} --views-file {views_file} --run-id {run_id} --force all"
)

#: Must stay identical to PROTOCOL.md §7.2 (60 columns). `init-history` writes this header.
HISTORY_COLUMNS = [
    "iteration", "run_id", "timestamp_utc", "git_commit", "git_dirty", "config_hash",
    "eval_version", "profile", "method", "ablation", "dataset_id", "scene",
    "split_fingerprint", "n_views", "n_held_out", "seed", "hw_fingerprint", "status",
    "fail_stage", "contended", "pipeline_exit_code", "views_file_sha256", "snapshot_sha256",
    "snapshot_dir", "registered_pct", "reproj_mean_px", "reproj_median_px", "track_len_mean",
    "intrinsics_pass_frac", "mask_iou_mean", "mask_iou_min", "dice_mean", "boundary_f",
    "contam_pct", "contam_coverage", "identity_pct", "mesh_components",
    "mesh_components_ge_0p1pct", "chamfer_l1_mm", "chamfer_l2_mm", "rms_cd_mm", "accuracy_mm",
    "completeness_mm", "fscore_1pct", "fscore_2pct", "normal_consistency", "psnr_masked",
    "ssim_masked", "lpips_masked", "texture_pct", "novel_ssim", "runtime_s_total",
    "peak_rss_mb", "peak_vram_mb", "peak_vram_delta_mb", "cpu_pct_mean", "gpu_pct_peak",
    "out_mb", "gates_passed", "notes",
]

#: PROTOCOL.md §6 matrix cells: (cell, dataset placeholder, method, profile, scenes-per-dataset).
MATRIX_CELLS = [
    (1, "D1", "pg_masked", "cpu_light", 1, "baseline on CPU"),
    (2, "D1", "pg_masked", "gpu_standard", 1, "baseline on GPU"),
    (3, "D1", "pg_unmasked", "cpu_light", 1, "ablation: masks off"),
    (4, "D1", "pg_unmasked", "gpu_standard", 1, "ablation: masks off, GPU"),
    (5, "D2", "pg_masked", "cpu_light", 3, "GT geometry + GT masks"),
    (6, "D2", "pg_masked", "gpu_standard", 3, "GT geometry on GPU"),
    (7, "D2", "pg_unmasked", "cpu_light", 3, "ablation: contamination vs shape error"),
    (8, "D2", "pg_unmasked", "gpu_standard", 3, "ablation on GPU"),
    (9, "D1", "pg_masked", "cpu_light", 1, "repeatability: same run twice"),
    (10, "-", "-", "-", 1, "harness selfcheck"),
]
DATASET_OF_SLOT = {"D1": "scene_01", "D2": "dtu"}

#: Numeric gates live in PROTOCOL.md §8 and need the iteration-1 evaluator.
NUMERIC_GATES = ("G1", "G2", "G3", "G4", "G6", "G7", "G8", "G9", "G10", "G11", "G14", "G15")
STRUCTURAL_GATES = ("G5", "G12", "G13")


# --------------------------------------------------------------------------- helpers


def fail(code: int, message: str) -> int:
    print(message, file=sys.stderr)
    return code


def utc_now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def git(*args: str) -> str:
    try:
        out = subprocess.run(["git", *args], cwd=str(REPO), capture_output=True, text=True,
                             timeout=20)
        return out.stdout.strip() if out.returncode == 0 else ""
    except (OSError, subprocess.SubprocessError):
        return ""


def hw_fingerprint() -> str:
    cpu = os_environ_get("PROCESSOR_IDENTIFIER") or "unknown-cpu"
    return (f"{cpu}|ram={proc.total_ram_gb()}GB|gpu={nvidia_name()}|"
            f"python={sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}")


def os_environ_get(key: str) -> str:
    import os

    return os.environ.get(key, "")


def nvidia_name() -> str:
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version",
                              "--format=csv,noheader"], capture_output=True, text=True, timeout=15)
        return out.stdout.strip().replace(", ", "/") if out.returncode == 0 else "none"
    except (OSError, subprocess.SubprocessError):
        return "none"


def eval_version() -> str:
    h = hashlib.sha256()
    for path in sorted(BENCH.rglob("*.py")) + [BENCH / "PROTOCOL.md"]:
        if path.is_file():
            h.update(path.relative_to(BENCH).as_posix().encode())
            h.update(path.read_bytes())
    return h.hexdigest()[:16]


def harness_config_hash(profile: str, method: str, ablation: str,
                        excluded: list[str]) -> str:
    """Comparability key. Deliberately excludes `run.id` (per-cell) but includes the view set."""
    blob = json.dumps({"profile": profile, "method": method, "ablation": ablation,
                       "exclude_views": sorted(excluded)}, sort_keys=True,
                      separators=(",", ":")).encode()
    return hashlib.sha256(blob).hexdigest()


def run_env() -> dict:
    import os

    env = dict(os.environ)
    env.update({"PYTHONHASHSEED": "0", "OMP_NUM_THREADS": "4", "MKL_NUM_THREADS": "4",
                "CUBLAS_WORKSPACE_CONFIG": ":4096:8"})
    return env


def load_ctx(args: argparse.Namespace) -> dict:
    return ds.load_registry(Path(args.registry))


def bout(args: argparse.Namespace) -> Path:
    return Path(args.output_root) / "benchmarks"


def output_root(args: argparse.Namespace) -> Path:
    return Path(args.output_root)


def ensure_history(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        with path.open("w", newline="", encoding="utf-8") as fh:
            csv.writer(fh).writerow(HISTORY_COLUMNS)


def append_history(path: Path, row: dict) -> None:
    ensure_history(path)
    with path.open("a", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["" if row.get(col) is None else row.get(col) for col in HISTORY_COLUMNS])


def scene_states(registry: dict) -> list[dict]:
    """One row per (dataset, scene) with usability and the reason it is unusable."""
    states = []
    for entry in registry["datasets"]:
        roots = entry.get("scene_roots") or {}
        if not roots:
            states.append({"dataset_id": entry["id"], "scene_id": None, "root": "",
                           "kind": entry["kind"], "approved": entry["approved"],
                           "usable": False, "n_images": 0, "ignored": [], "layout": "",
                           "reason": "no scene_roots resolved yet (see layout_assumption)"})
            continue
        for scene_id, root in roots.items():
            state = ds.inspect(entry, REPO / root)
            state["scene_id"] = scene_id
            states.append(state)
    return states


def prepare_scene(entry: dict, scene_id: str, split_dir: Path) -> dict:
    """Validate one scene, compute the split, write the split CSV. Raises DatasetError."""
    root = REPO / entry["scene_roots"][scene_id]
    disc = ds.discover_scene(entry["id"], scene_id, root, entry["kind"],
                             entry.get("images_dir_name", "images"))
    rows = split_names(disc.names)
    conflicts = image_name_conflicts(rows)
    if conflicts:
        detail = "; ".join(f"{name} <- {paths}" for name, paths in sorted(conflicts.items())[:3])
        raise ds.DatasetError("invalid",
                              f"{entry['id']}/{scene_id}: duplicate image names break the views-file "
                              f"addressing: {detail}")
    split_dir.mkdir(parents=True, exist_ok=True)
    split_path = split_dir / f"{entry['id']}__{scene_id}.split.csv"
    split_path.write_text(split_rows_to_csv(rows) + "\n", encoding="utf-8", newline="\n")
    return {"dataset_id": entry["id"], "scene_id": scene_id, "rows": rows,
            "n_views": len(rows),
            "n_held_out": sum(1 for _i, _n, role in rows if role == "held_out"),
            "fingerprint": fingerprint(rows),
            "held_out": held_out_names(rows),
            "split_path": split_path, "layout": disc.layout, "ignored": disc.ignored,
            "low_n": len(rows) < 16}


def resolve_cells(args: argparse.Namespace, registry: dict) -> list[dict]:
    """Expand the §6 matrix into concrete (dataset, scene, method, profile) runs."""
    cells = []
    for cell, slot, method, profile, _scenes, purpose in MATRIX_CELLS:
        if cell == 10:
            continue
        dataset_id = DATASET_OF_SLOT.get(slot)
        if dataset_id is None:
            continue
        if args.dataset and dataset_id != args.dataset:
            continue
        try:
            entry = ds.find_entry(registry, dataset_id)
        except ds.DatasetError:
            continue  # dataset not registered on this host: the cell simply does not run
        for scene_id in (entry.get("scene_roots") or {}):
            if args.scene and scene_id != args.scene:
                continue
            if args.method and method != args.method:
                continue
            if args.profile and profile != args.profile:
                continue
            cells.append({
                "cell": cell, "dataset_id": dataset_id, "scene_id": scene_id,
                "method": method, "profile": profile, "purpose": purpose,
                "ablation": "masks_off" if method.endswith("unmasked") else "",
                "run_id": (f"i{args.iteration}__{dataset_id}__{scene_id}__{method}__{profile}"
                           + ("__rpt" if cell == 9 else "")),
            })
    if getattr(args, "cell", None):
        cells = [c for c in cells if c["cell"] == args.cell]
    return cells


def build_command(template: str, subs: dict) -> list[str]:
    if "\\" in template:
        raise ValueError(
            "pipeline template contains a backslash: shlex treats it as an escape character and "
            "would corrupt Windows paths. Use forward slashes (substituted paths already are).")
    return shlex.split(template.format(**subs))


def strip_force(cmd: list[str]) -> list[str]:
    """Remove `--force X` / `--force=X` so a leak-check run reuses the cached camera solution."""
    out: list[str] = []
    skip_next = False
    for token in cmd:
        if skip_next:
            skip_next = False
            continue
        if token == "--force":
            skip_next = True
            continue
        if token.startswith("--force="):
            continue
        out.append(token)
    return out


def geometry_hashes(manifest: dict) -> dict:
    """The subset of a snapshot manifest that represents reconstructed geometry."""
    keep = re.compile(r"^(final/object\.(ply|glb)|reconstructions/[^/]+/(mesh|isolated_mesh)\.ply)$")
    return {rel: meta["sha256"] for rel, meta in manifest["files"].items() if keep.match(rel)}


# --------------------------------------------------------------------------- commands


def cmd_discover(args: argparse.Namespace) -> int:
    registry = load_ctx(args)
    states = scene_states(registry)
    print(f"repo={REPO}")
    print(f"{'dataset':18s} {'scene':10s} {'kind':7s} {'present':8s} {'appr':5s} {'n_img':6s} "
          f"{'state'}")
    for s in states:
        root_ok = bool(s["root"]) and (REPO / s["root"]).is_dir()
        print(f"{s['dataset_id']:18s} {str(s['scene_id']):10s} {s['kind']:7s} "
              f"{str(root_ok):8s} {str(s['approved']):5s} {s['n_images']:<6d} "
              f"{'OK' if s['usable'] else 'SKIP: ' + str(s['reason'])}")
    usable = [s for s in states if s["usable"]]
    print(f"\nusable scenes: {len(usable)}/{len(states)}")
    if not usable:
        print("nothing to measure: no scene is present, approved and valid.")
    return EXIT_OK


STUB_PIPELINE = '''
import argparse, hashlib, json, pathlib, sys
STAGES = ["ingest", "detect", "identity", "segment", "preprocess", "cameras",
          "reconstruct", "isolate", "export"]
STAGE_DIR = {"ingest": "datasets", "detect": "detections", "identity": "detections",
             "segment": "masks", "preprocess": "datasets/stats_preprocess.json",
             "cameras": "cameras", "reconstruct": "reconstructions/photogrammetry",
             "isolate": "pointclouds", "export": "final"}
ap = argparse.ArgumentParser()
ap.add_argument("--output", required=True)
ap.add_argument("--data", required=True)
ap.add_argument("--views-file", required=True)
ap.add_argument("--run-id", required=True)
ap.add_argument("--leak", action="store_true", help="declare held-out views as used")
ap.add_argument("--leak-excluded", action="store_true", help="declare a wrong views_excluded set")
ap.add_argument("--leak-masks", action="store_true", help="omit drop_reason=held_out on mask rows")
ap.add_argument("--always-skip", action="store_true", help="simulate an all-cache-hit run (R1)")
ap.add_argument("--reads-excluded", action="store_true", help="open a held-out image (L3 must fail)")
ap.add_argument("--fake-excluded", action="store_true",
                help="write a wrong views.excluded[] to the live tree (R3 interference test)")
ap.add_argument("--bad-metadata", action="store_true", help="claim Y-up with up.applied false (R6)")
ap.add_argument("--from", dest="from_stage", default="ingest")
ap.add_argument("--to", dest="to_stage", default="export")
ap.add_argument("--config"); ap.add_argument("--profile")
ap.add_argument("--force", action="append", default=[])
a = ap.parse_args()
out = pathlib.Path(a.output); data = pathlib.Path(a.data)
all_views = sorted(p.name for p in data.iterdir() if p.suffix.lower() in (".jpg", ".png"))
excluded = [ln.strip() for ln in pathlib.Path(a.views_file).read_text().splitlines()
            if ln.strip() and not ln.strip().startswith("#")]
excluded = [v for v in excluded if v in all_views]
used = all_views if a.leak else [v for v in all_views if v not in set(excluded)]
declared_excluded = excluded[:-1] if a.leak_excluded and excluded else excluded
forced = set(STAGES) if "all" in set(a.force) else set(a.force)

if a.reads_excluded and excluded:
    # Simulates a leaked read: the harness holds an exclusive lock, so this raises PermissionError.
    (data / excluded[0]).read_bytes()

def stage_status(stage):
    if a.always_skip:
        return "skipped", True
    return ("ok", False) if stage in forced else ("skipped", True)

for rel, blob in {
    "datasets/manifest.json": {"n": len(all_views)},
    "datasets/index.json": {"views": all_views},
    "detections/identity.json": {"accepted": used},
    "cameras/camera_models.json": {"views": all_views},
    "cameras/report.json": {"registered_fraction": 1.0},
    "pointclouds/object_points.ply": "ply-stub",
    "reconstructions/photogrammetry/mesh.ply": "ply-stub-a" + str(len(used)),
    "final/object.glb": "glb-stub",
    "final/object.obj": "obj-stub",
    "final/object.mtl": "newmtl material_0",
    "final/object.ply": "ply-stub-a" + str(len(used)),
    "final/object_texture_0.png": "png-stub",
    "final/evaluation.json": {"ground_truth": False, "proxies": []},
    "final/metadata.json": {
        "run_id": a.run_id,
        "units": {"scale": "unscaled", "metres_per_unit": None,
                  "output_up_axis": "Y" if a.bad_metadata else None},
        "up": {"applied": False, "confidence": 0.0},
        "isolation": {"visibility": "none" if a.bad_metadata else "mesh_zbuffer",
                      "mask_votes": True}},
}.items():
    p = out / rel; p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(blob) if not isinstance(blob, str) else blob, encoding="utf-8")
masks = {"schema_version": 1, "views": []}
for name in all_views:
    held = name in set(excluded)
    masks["views"].append({
        "view_id": all_views.index(name), "image_name": name,
        "mask_path": None if held else "masks/" + pathlib.Path(name).stem + ".png",
        "mask_state": None if held else "clean",
        "drop_reason": (None if a.leak_masks else "held_out") if held else None})
(out / "masks").mkdir(parents=True, exist_ok=True)
(out / "masks" / "masks.json").write_text(json.dumps(masks), encoding="utf-8")
viewset = {"schema_version": 1,
           "views_file_sha256": hashlib.sha256(
               pathlib.Path(a.views_file).read_bytes()).hexdigest(),
           "views": [{"image_name": n,
                      "excluded": n in set(excluded),
                      "drop_reason": "held_out" if n in set(excluded) else None}
                     for n in all_views],
           "counts": {"included": len(used), "excluded": len(excluded)}}
(out / "datasets" / "viewset.json").write_text(json.dumps(viewset), encoding="utf-8")
stages = {}
for s in ("cameras", "segment", "preprocess", "reconstruct", "isolate", "export"):
    stages[s] = {"views_used": all_views if s == "cameras" else used,
                 "views_excluded": [] if s == "cameras" else declared_excluded}
(out / "run_manifest.json").write_text(json.dumps(
    {"schema_version": 1, "run_id": a.run_id, "config_hash": "stub",
     "views": {"total": len(all_views), "active": len(used),
               "excluded": [] if a.fake_excluded else excluded},
     "stages": stages}), encoding="utf-8")
lo, hi = STAGES.index(a.from_stage), STAGES.index(a.to_stage)
for s in STAGES[lo:hi + 1]:
    status, skipped = stage_status(s)
    path = STAGE_DIR[s]
    p = (out / path) if path.endswith(".json") else (out / path / "stats.json")
    p.parent.mkdir(parents=True, exist_ok=True)
    if s == "preprocess":
        p = out / "datasets" / "stats_preprocess.json"
    p.write_text(json.dumps({
        "schema_version": 1, "stage": s, "run_id": a.run_id, "status": status,
        "skipped": skipped, "runtime_s": 0.0 if skipped else 0.01,
        "views_used": all_views if s == "cameras" else used,
        "views_excluded": [] if s == "cameras" else declared_excluded}), encoding="utf-8")
sys.exit(0)
'''


def harness_e2e(tmp_root: Path) -> tuple[list[str], list[str]]:
    """End-to-end check of F9/F2/R1/R3 with a stub pipeline (no real pipeline exists yet).

    Proves: unique run ids, views-file passing, snapshot + per-file SHA-256, the final-artefact
    contract (R5), metadata coherence (R4/R6), L1 read from the *recorded snapshot* (R3), L3 PASS on a
    real re-run, and L3 FAIL when a stage is skipped (R1).
    """
    problems: list[str] = []
    evidence: list[str] = []
    root = tmp_root / "e2e"
    photos = root / "scene" / "photos"
    photos.mkdir(parents=True)
    for i in range(6):
        (photos / f"IMG_{i:02d}.jpg").write_bytes(b"not-a-real-jpeg")
    registry = root / "registry.json"
    registry.write_text(json.dumps({"datasets": [
        {"id": "scene_01", "kind": "user", "scene_roots": {"scene_01": photos.as_posix()},
         "gt_geometry": False, "approved": True, "download_gb_estimate": 0}]}), encoding="utf-8")
    stub = root / "stub_pipeline.py"
    stub.write_text(STUB_PIPELINE, encoding="utf-8")
    out_root = root / "out"
    run_id = "i99__scene_01__scene_01__pg_masked__cpu_light"
    run_dir = out_root / "benchmarks" / "runs" / run_id

    def invoke(*extra: str, cell: int = 1) -> subprocess.CompletedProcess:
        return subprocess.run(
            [sys.executable, str(BENCH / "run.py"), "run", "--iteration", "99",
             "--registry", str(registry), "--output-root", str(out_root),
             "--dataset", "scene_01", "--cell", str(cell), *extra],
            capture_output=True, text=True, cwd=str(root))

    def leakcheck(*stub_flags: str) -> subprocess.CompletedProcess:
        template = (f'"{Path(sys.executable).as_posix()}" "{stub.as_posix()}" '
                    f'--profile {{profile}} --data {{data}} --views-file {{views_file}} '
                    f'--run-id {{run_id}} --output {{output}} {" ".join(stub_flags)}')
        return subprocess.run(
            [sys.executable, str(BENCH / "run.py"), "leakcheck", "--iteration", "99",
             "--run", run_id, "--registry", str(registry), "--output-root", str(out_root),
             "--pipeline-cmd", template],
            capture_output=True, text=True, cwd=str(root))

    base = (f'"{Path(sys.executable).as_posix()}" "{stub.as_posix()}" --profile {{profile}} '
            f'--data {{data}} --views-file {{views_file}} --run-id {{run_id}} '
            f'--output {{output}} --force all')
    ok = invoke("--pipeline-cmd", base)
    hist = out_root / "benchmarks" / "history.csv"
    if ok.returncode != 0:
        problems.append(f"e2e: clean run exited {ok.returncode}: "
                        f"{(ok.stderr or ok.stdout).strip().splitlines()[-1:]}")
        return problems, evidence
    record = json.loads((run_dir / "record.json").read_text(encoding="utf-8"))
    if record["status"] != "ok":
        problems.append(f"e2e: status {record['status']} != ok "
                        f"({record['exclusion']['problems']} / "
                        f"{record['final_contract']['problems']})")
    if record["snapshot"]["missing_required"]:
        problems.append(f"e2e: missing required {record['snapshot']['missing_required']}")
    if not (run_dir / "artifacts" / "run_manifest.json").is_file():
        problems.append("e2e: run_manifest.json was not snapshotted (R3)")
    if not (run_dir / "artifacts" / "final" / "object.obj").is_file():
        problems.append("e2e: final/object.obj was not snapshotted (R5)")
    if not (run_dir / "views.heldout.txt").is_file():
        problems.append("e2e: views-file not written next to the record")
    with hist.open(newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    if len(rows) != 1 or len(rows[0]["snapshot_sha256"]) != 64:
        problems.append(f"e2e: history row lacks a snapshot hash ({len(rows)} rows)")
    if (out_root / "masks" / "scene_01").exists():
        problems.append("e2e: a <dataset>/<scene> namespace was created (flat layout broken)")

    # R6/R4 + L1 negatives: each must be rejected with a specific diagnosis.
    for flag, label, keyword in (
            ("--bad-metadata", "Y-up claim with up.applied=false (R6)", "output_up_axis"),
            ("--leak", "held-out view in views_used", "held-out views as used"),
            ("--leak-excluded", "wrong views_excluded set", "views_excluded"),
            ("--leak-masks", "missing drop_reason=held_out", "drop_reason")):
        bad = invoke("--pipeline-cmd", base + f" {flag}", "--overwrite-snapshot")
        if bad.returncode == 0:
            problems.append(f"e2e: {label} was not rejected")
        record3 = json.loads((run_dir / "record.json").read_text(encoding="utf-8"))
        joined = " ".join(record3["exclusion"]["problems"]
                          + record3["final_contract"]["problems"])
        if record3["status"] == "ok" or keyword not in joined:
            problems.append(f"e2e: {label} not diagnosed with '{keyword}' (got {joined!r})")

    # Restore the clean record for the leak checks (a later cell must not interfere: R3).
    if invoke("--pipeline-cmd", base, "--overwrite-snapshot").returncode != 0:
        problems.append("e2e: re-recording the clean run failed")
        return problems, evidence

    leak_path = out_root / "benchmarks" / "leak_check" / run_id / "leak.json"
    windows = os.name == "nt"
    # Exclusive byte-range locks are mandatory on Windows only; elsewhere L3 reports UNSUPPORTED and
    # the leak check exits 4 rather than pretending to lock. The selfcheck must pass on both, honestly.
    expected_exit = 0 if windows else 4
    expected_verdict = "PASS" if windows else "UNSUPPORTED"
    good = leakcheck()
    if good.returncode != expected_exit:
        problems.append(f"e2e: leakcheck (clean stub) exited {good.returncode}, expected "
                        f"{expected_exit}: {(good.stderr or good.stdout).strip().splitlines()[-3:]}")
    else:
        report = json.loads(leak_path.read_text(encoding="utf-8"))
        l1_root = report["checks"]["L1_declared"].get("root", "")
        if not l1_root.endswith("artifacts"):
            problems.append(f"e2e: L1 did not read the run snapshot (root={l1_root})")
        if not report["checks"]["L1_declared"]["ok"]:
            problems.append("e2e: L1 failed on the clean stub")
        verdict = report["checks"]["L3_no_read"]["verdict"]
        stages = report["checks"]["L3_no_read"].get("stages", {})
        evidence.append(f"L3: verdict={verdict} (expected {expected_verdict}), stages="
                        f"{ {k: v.get('status') for k, v in stages.items()} }, "
                        f"L1 root=.../{Path(l1_root).name}")
        if verdict != expected_verdict:
            problems.append(f"e2e: L3 verdict {verdict!r}, expected {expected_verdict!r}")

    if windows:
        # A skipped (cache-hit) downstream run must FAIL, never pass vacuously.
        skipped = leakcheck("--always-skip")
        if skipped.returncode == 0:
            problems.append("e2e: L3 passed although every honouring stage skipped")
        else:
            report = json.loads(leak_path.read_text(encoding="utf-8"))
            l3 = report["checks"]["L3_no_read"]
            evidence.append(f"L3 negative (--always-skip): exit={skipped.returncode}, "
                            f"verdict={l3['verdict']!r}, "
                            f"stage_problems={len(l3.get('stage_problems', []))}")
            if "did not execute" not in l3["verdict"]:
                problems.append(f"e2e: L3 negative verdict not diagnosed: {l3['verdict']}")
            if not l3.get("stage_problems"):
                problems.append("e2e: L3 negative reported no stage problems")

        # A stub that opens a held-out image must be caught by the lock, not ignored.
        reader = leakcheck("--reads-excluded")
        report = json.loads(leak_path.read_text(encoding="utf-8"))
        l3 = report["checks"]["L3_no_read"]
        evidence.append(f"L3 read-attempt (--reads-excluded): exit={reader.returncode}, "
                        f"verdict={l3['verdict']!r}, locked={l3.get('locked_files')}")
        if reader.returncode == 0 or "read of excluded content" not in l3["verdict"]:
            problems.append(f"e2e: L3 did not catch a read of an excluded image: {l3['verdict']}")
        if not l3.get("locked_files"):
            problems.append("e2e: L3 locked no files, so the read-attempt test proved nothing")
    else:
        evidence.append("L3 skip/read-attempt negatives not run here: exclusive locks are "
                        "Windows-only")

    # A second cell overwrites the live flat tree with a *wrong* manifest; the first run's leak check
    # must still read its own snapshot and pass.
    second = invoke("--pipeline-cmd", base + " --fake-excluded", "--overwrite-snapshot", cell=3)
    if second.returncode == 0:
        problems.append("e2e: a pipeline declaring no exclusions was not rejected")
    after = leakcheck()
    report = json.loads(leak_path.read_text(encoding="utf-8"))
    live_manifest = out_root / "run_manifest.json"
    live_excluded = (json.loads(live_manifest.read_text(encoding="utf-8")).get("views", {})
                     .get("excluded") if live_manifest.is_file() else "missing")
    evidence.append(f"run-scoping: live manifest excluded={live_excluded!r}; "
                    f"leakcheck(cell 1) exit={after.returncode}, "
                    f"L1={'PASS' if report['checks']['L1_declared']['ok'] else 'FAIL'}")
    if not report["checks"]["L1_declared"]["ok"]:
        problems.append("e2e: leakcheck read the live tree instead of the run snapshot")
    if windows and after.returncode != 0:
        problems.append(f"e2e: leakcheck(cell 1) exited {after.returncode} after another cell")
    return problems, evidence


def cmd_selfcheck(args: argparse.Namespace) -> int:
    problems: list[str] = []
    evidence: list[str] = []
    tmp_root = Path(tempfile.mkdtemp(prefix="obj3d-selfcheck-"))
    try:
        # 1. normative split
        for n, expected in [(4, [3]), (7, [6]), (8, [7]), (40, [7, 15, 23, 31, 39]),
                            (64, [7, 15, 23, 31, 39, 47, 55, 63])]:
            got = split_names([f"v{i:03d}.jpg" for i in range(n)])
            if [i for i, _n, r in got if r == "held_out"] != expected:
                problems.append(f"split({n}) held-out mismatch")
        for n in (0, 1, 3):
            try:
                split_names([f"v{i}.jpg" for i in range(n)])
                problems.append(f"split({n}) did not raise InvalidDataset")
            except InvalidDataset:
                pass
        # 2. fingerprint stability (order independence + pinned value)
        fixed = [f"view_{i:03d}.jpg" for i in range(12)]
        fp = fingerprint(split_names(fixed))
        if fingerprint(split_names(list(reversed(fixed)))) != fp:
            problems.append("fingerprint depends on input order")
        pinned = "847a437d49ab20bee5497e5b89bc47898865533f7712cffbf02e66b5ff2c4988"
        if fp != pinned:
            problems.append(f"split fingerprint changed: {fp} != {pinned}")
        # 3. duplicate image names must be detectable (views-file addresses by basename)
        dup = split_names(["a/x.jpg", "b/x.jpg", "y.jpg", "z.jpg"])
        if "x.jpg" not in image_name_conflicts(dup):
            problems.append("duplicate image names not detected")
        # 4. history header (created on first run: a fresh clone has no output/ tree)
        history = bout(args) / "history.csv"
        ensure_history(history)
        with history.open(newline="", encoding="utf-8") as fh:
            header = next(csv.reader(fh), [])
        if header != HISTORY_COLUMNS:
            problems.append(f"history.csv header mismatch ({len(header)} vs "
                            f"{len(HISTORY_COLUMNS)} columns)")
        # 5. registry schema
        try:
            registry = ds.load_registry(Path(args.registry))
        except (OSError, ValueError) as exc:
            registry = {"datasets": []}
            problems.append(f"registry: {exc}")
        # 6. documented DTU layout: images/ discovered, masks/ never discovered
        dtu = tmp_root / "dtu"
        (dtu / "scan_a" / "images").mkdir(parents=True)
        (dtu / "scan_a" / "masks").mkdir(parents=True)
        for i in range(8):
            (dtu / "scan_a" / "images" / f"{i:03d}.jpg").write_bytes(b"x")
            (dtu / "scan_a" / "masks" / f"{i:03d}.png").write_bytes(b"x")
        (dtu / "scan_a" / "images" / "Thumbs.db").write_bytes(b"x")
        disc = ds.discover_scene("dtu", "scan_a", dtu / "scan_a" / "images", "public")
        if len(disc.names) != 8 or any(n.endswith(".png") for n in disc.names):
            problems.append(f"DTU layout: expected 8 jpg views, got {disc.names}")
        if "Thumbs.db" not in disc.ignored:
            problems.append("DTU layout: Thumbs.db not recorded as ignored")
        # 7. rejects: stray non-image, mask-like image, wrong directory name
        (dtu / "scan_a" / "images" / "notes.txt").write_bytes(b"x")
        for maker, label in [
            (lambda: ds.discover_scene("dtu", "s", dtu / "scan_a" / "images", "public"),
             "non-image file in images/"),
        ]:
            try:
                maker()
                problems.append(f"DTU layout: did not reject {label}")
            except ds.DatasetError as exc:
                if exc.code != "invalid":
                    problems.append(f"DTU layout: wrong error code for {label}: {exc.code}")
        (dtu / "scan_a" / "images" / "notes.txt").unlink()
        (dtu / "scan_a" / "images" / "000_mask.png").write_bytes(b"x")
        try:
            ds.discover_scene("dtu", "s", dtu / "scan_a" / "images", "public")
            problems.append("DTU layout: did not reject a mask-like PNG in images/")
        except ds.DatasetError:
            pass
        (dtu / "scan_a" / "images" / "000_mask.png").unlink()
        try:
            ds.discover_scene("dtu", "s", dtu / "scan_a", "public")
            problems.append("DTU layout: did not reject a non-images/ root")
        except ds.DatasetError:
            pass
        # 8. user layout: one level of subdirs allowed, masks/ dir rejected, deeper nesting rejected
        user = tmp_root / "user"
        (user / "trip").mkdir(parents=True)
        for i in range(5):
            (user / f"IMG_{i}.jpg").write_bytes(b"x")
        (user / "trip" / "IMG_A.jpg").write_bytes(b"x")
        (user / "notes.txt").write_bytes(b"x")
        u = ds.discover_scene("scene_01", "scene_01", user, "user")
        if len(u.names) != 6 or "notes.txt" in u.names:
            problems.append(f"user layout: expected 6 views, got {u.names}")
        (user / "masks").mkdir()
        (user / "masks" / "IMG_0.png").write_bytes(b"x")
        try:
            ds.discover_scene("scene_01", "scene_01", user, "user")
            problems.append("user layout: did not reject a masks/ subdirectory")
        except ds.DatasetError:
            pass
        # 9. views-file: sorted, commented, hashed, round-trips
        vf = tmp_root / "views.txt"
        sha = leak.write_views_file(vf, ["b.jpg", "a.jpg"], note="selfcheck")
        text = vf.read_text(encoding="utf-8")
        if not text.startswith("#") or text.index("a.jpg") > text.index("b.jpg"):
            problems.append("views-file: not commented or not sorted")
        if sha != hashlib.sha256(text.encode("utf-8")).hexdigest():
            problems.append("views-file: sha256 does not match written bytes")
        # 10. exclusive lock actually denies reads to another process (L3 depends on this)
        locked = tmp_root / "held_out.jpg"
        locked.write_bytes(b"held-out-bytes" * 10)
        if os.name == "nt":
            with leak.ExclusiveLocks([locked]):
                child = subprocess.run([sys.executable, "-c", f"open(r'{locked}','rb').read()"],
                                       capture_output=True, text=True)
            if child.returncode == 0:
                problems.append("exclusive lock: a child process read a locked file")
            after_run = subprocess.run(
                [sys.executable, "-c", f"print(len(open(r'{locked}','rb').read()))"],
                capture_output=True, text=True)
            if after_run.returncode != 0:
                problems.append("exclusive lock: file still unreadable after release")
        else:
            # Windows-only by design: elsewhere the check must fail closed, never pretend to lock.
            try:
                leak.ExclusiveLocks([locked]).acquire()
                problems.append("exclusive lock: acquire() did not raise LockUnsupported here")
            except leak.LockUnsupported:
                pass
        # 11. snapshot: declared files hashed, digest stable, caches excluded, required tracked (R5)
        out = tmp_root / "out"
        for rel, blob in {
                "run_manifest.json": b"{}",
                "datasets/manifest.json": b"{}", "datasets/index.json": b"{}",
                "datasets/viewset.json": b"{}",
                "detections/identity.json": b"{}", "masks/masks.json": b"{}",
                "cameras/camera_models.json": b"{}", "cameras/report.json": b"{}",
                "final/object.glb": b"g", "final/object.obj": b"o", "final/object.mtl": b"m",
                "final/object.ply": b"p", "final/object_texture_0.png": b"t",
                "final/metadata.json": b'{"units":{"output_up_axis":null},'
                                        b'"up":{"applied":false},'
                                        b'"isolation":{"visibility":"mesh_zbuffer"}}',
                "final/evaluation.json": b"{}",
                "cameras/colmap.db": b"c" * 32,
                "reconstructions/photogrammetry/work/scratch.bin": b"s" * 64}.items():
            (out / rel).parent.mkdir(parents=True, exist_ok=True)
            (out / rel).write_bytes(blob)
        man = snapshot.take_snapshot(out, tmp_root / "snap")
        if man["missing_required"]:
            problems.append(f"snapshot: unexpected missing required {man['missing_required']}")
        if "cameras/colmap.db" in man["files"] or any("work/" in r for r in man["files"]):
            problems.append("snapshot: copied a cache/scratch path")
        if man["digest"] != snapshot.take_snapshot.__globals__["manifest_digest"](man["files"]):
            problems.append("snapshot: digest not reproducible from its manifest")
        ok_verify, verify_problems = snapshot.verify(tmp_root / "snap", man["digest"])
        if not ok_verify or verify_problems:
            problems.append(f"snapshot: verify() rejected a good snapshot {verify_problems}")
        if snapshot.digest_of(tmp_root / "snap") != man["digest"]:
            problems.append("snapshot: digest_of() disagrees with take_snapshot()")
        (tmp_root / "snap" / "final" / "object.glb").write_bytes(b"tampered")
        if snapshot.verify(tmp_root / "snap", man["digest"])[0]:
            problems.append("snapshot: verify() accepted a tampered snapshot")
        if snapshot.digest_of(tmp_root / "snap") == man["digest"]:
            problems.append("snapshot: digest_of() did not detect the tamper")
        (tmp_root / "snap" / "final" / "object.glb").write_bytes(b"g")
        # final-artefact contract: a Y-up claim with up.applied=false must fail (R6).
        bad_meta = finalcheck.check_final_contract(
            tmp_root / "snap", [],
        )
        if not bad_meta["ok"]:
            problems.append(f"final contract: rejected a coherent snapshot {bad_meta['problems']}")
        (out / "final" / "metadata.json").write_bytes(
            b'{"units":{"output_up_axis":"Y"},"up":{"applied":false},'
            b'"isolation":{"visibility":"dense_depth"}}')
        bad = finalcheck.check_final_contract(out, [])
        if bad["ok"] or "output_up_axis" not in " ".join(bad["problems"]):
            problems.append(f"final contract: Y-up claim not caught ({bad['problems']})")
        (out / "final" / "metadata.json").write_bytes(
            b'{"units":{"output_up_axis":null},"up":{"applied":false},'
            b'"isolation":{"visibility":"none"}}')
        bad = finalcheck.check_final_contract(out, [])
        if bad["ok"] or "mask-vote-only" not in " ".join(bad["problems"]):
            problems.append(f"final contract: mask-vote-only not caught ({bad['problems']})")
        try:
            snapshot.take_snapshot(out, tmp_root / "snap")
            problems.append("snapshot: overwrote an existing snapshot without --overwrite")
        except FileExistsError:
            pass
        # 12. no data -> exit 2 (hermetic registry, real subprocess)
        empty_reg = tmp_root / "registry.json"
        empty_reg.write_text(json.dumps({"datasets": [
            {"id": "ghost", "kind": "user", "scene_roots": {"ghost": "nowhere/ghost"},
             "gt_geometry": False, "approved": True, "download_gb_estimate": 0}]}),
            encoding="utf-8")
        for command in ("prepare", "run"):
            proc_result = subprocess.run(
                [sys.executable, str(BENCH / "run.py"), command, "--iteration", "1",
                 "--registry", str(empty_reg), "--output-root", str(tmp_root / "o")],
                capture_output=True, text=True)
            if proc_result.returncode != EXIT_NO_DATA:
                problems.append(f"no-data '{command}' exited {proc_result.returncode}, "
                                f"expected {EXIT_NO_DATA}")
            if "SKIP" not in (proc_result.stdout + proc_result.stderr):
                problems.append(f"no-data '{command}' printed no SKIP message")
        # 13. default pipeline template parses and carries the required flags
        try:
            tokens = build_command(DEFAULT_TEMPLATE, {
                "config": "configs/default.yaml", "profile": "cpu_light", "data": "data/x",
                "views_file": "v.txt", "run_id": "i1__x", "output": "output"})
        except (KeyError, ValueError) as exc:
            tokens = []
            problems.append(f"default template does not format: {exc}")
        for flag in ("--views-file", "--run-id", "--force"):
            if flag not in tokens:
                problems.append(f"default template missing {flag}")
        try:
            build_command(r"python -m obj3d run --data .\photos", {})
        except ValueError:
            pass
        else:
            problems.append("backslash template guard missing")
        # 15. end-to-end harness check with a stub pipeline (F9 snapshot, F2 L1, R1 L3, R5/R6)
        e2e_problems, e2e_evidence = harness_e2e(tmp_root)
        problems.extend(e2e_problems)
        evidence.extend(e2e_evidence)
        # 15. label schemas where present
        for entry in registry["datasets"]:
            tfile = LABELS / entry["id"] / "target.json"
            if tfile.exists():
                try:
                    json.loads(tfile.read_text(encoding="utf-8"))
                except json.JSONDecodeError as exc:
                    problems.append(f"{tfile.name}: invalid JSON ({exc})")
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)

    if problems:
        print("SELFCHECK FAIL")
        for problem in problems:
            print(f"  - {problem}")
        return EXIT_INTERNAL
    print("SELFCHECK OK")
    print(f"  split fingerprint (12 fixed names) = {fp}")
    print(f"  history columns = {len(HISTORY_COLUMNS)}")
    print(f"  registry datasets = {len(registry['datasets'])}")
    for line in evidence:
        print(f"  {line}")
    print("  cases: split, fingerprint, dup-names, history, registry, dtu-layout, user-layout, "
          "views-file, exclusive-lock, snapshot+tamper, final-contract, no-data=2, "
          "template, harness-e2e(stub), labels")
    return EXIT_OK


def cmd_init_history(args: argparse.Namespace) -> int:
    history = bout(args) / "history.csv"
    history.parent.mkdir(parents=True, exist_ok=True)
    if history.exists():
        with history.open(newline="", encoding="utf-8") as fh:
            rows = list(csv.reader(fh))
        data_rows = len(rows) - 1 if rows else 0
        if not args.force:
            print(f"exists, not rewritten: {history} ({data_rows} data rows)")
            return EXIT_OK
        if data_rows:
            return fail(EXIT_INTERNAL,
                        f"REFUSED: {history} already has {data_rows} data rows; the header is "
                        f"append-only history, not a schema to edit")
        with history.open("w", newline="", encoding="utf-8") as fh:
            csv.writer(fh).writerow(HISTORY_COLUMNS)
        print(f"rewrote header of {history}: {len(HISTORY_COLUMNS)} columns, 0 data rows")
        return EXIT_OK
    ensure_history(history)
    print(f"created {history} with {len(HISTORY_COLUMNS)} columns, 0 rows")
    return EXIT_OK


def cmd_prepare(args: argparse.Namespace) -> int:
    registry = load_ctx(args)
    states = scene_states(registry)
    usable = [s for s in states if s["usable"]]
    for state in states:
        if not state["usable"]:
            print(f"SKIP: {state['dataset_id']}/{state['scene_id']} ({state['reason']})")
    if not usable:
        return fail(EXIT_NO_DATA, "SKIP: no datasets available (data/ absent or unapproved); "
                                  "nothing measured")
    split_dir = bout(args) / "splits"
    invalid = EXIT_OK
    for state in usable:
        entry = ds.find_entry(registry, state["dataset_id"])
        try:
            info = prepare_scene(entry, state["scene_id"], split_dir)
        except ds.DatasetError as exc:
            print(f"INVALID: {exc}")
            invalid = EXIT_INVALID_DATASET
            continue
        flags = " LOW-N" if info["low_n"] else ""
        print(f"{info['dataset_id']}/{info['scene_id']}: n_views={info['n_views']} "
              f"held_out={info['n_held_out']}{flags} fingerprint={info['fingerprint']}")
        print(f"  wrote {info['split_path']}")
        print(f"  excluded views: {', '.join(info['held_out']) or '(none)'}")
        if info["dataset_id"] == "scene_01" or entry["kind"] == "user":
            target = LABELS / info["dataset_id"] / "target.json"
            if not target.exists():
                print(f"BLOCKED: {target} missing (user must confirm the target object; §2.1)")
                invalid = EXIT_INVALID_DATASET
    return invalid


def cmd_run(args: argparse.Namespace) -> int:
    registry = load_ctx(args)
    cells = resolve_cells(args, registry)
    states = scene_states(registry)
    usable = {(s["dataset_id"], s["scene_id"]) for s in states if s["usable"]}

    if args.dry_run:
        print(f"matrix for iteration {args.iteration} (PROTOCOL.md §6): profiles cpu_light + "
              f"gpu_standard; gpu_high SKIPPED-BY-POLICY (4 GB VRAM)")
        print(f"{'run_id':62s} {'views':5s} {'held':4s} snapshot")
        total = 0
        for cell in cells:
            key = (cell["dataset_id"], cell["scene_id"])
            if key not in usable:
                print(f"{cell['run_id']:62s} {'SKIP':5s} {'-':4s} "
                      f"(cell {cell['cell']}: dataset/scene not usable)")
                continue
            try:
                entry = ds.find_entry(registry, cell["dataset_id"])
                info = prepare_scene(entry, cell["scene_id"], bout(args) / "splits")
                counts = f"{info['n_views']:<5d} {info['n_held_out']:<4d}"
            except ds.DatasetError as exc:
                counts = f"INVALID ({exc})"
            total += 1
            print(f"{cell['run_id']:62s} {counts} {bout(args) / 'runs' / cell['run_id']}")
        print(f"\nwould execute {total} measurement runs")
        for state in states:
            print(f"  {state['dataset_id']}/{state['scene_id']}: "
                  f"{'usable' if state['usable'] else 'SKIP: ' + str(state['reason'])}")
        if not total:
            print("nothing can be measured: no scene is present, approved and valid.")
        return EXIT_OK

    if not cells or not any((c["dataset_id"], c["scene_id"]) in usable for c in cells):
        return fail(EXIT_NO_DATA, "SKIP: no datasets available (data/ absent or unapproved); "
                                  "nothing measured")

    template = args.pipeline_cmd or DEFAULT_TEMPLATE
    runs_dir = bout(args) / "runs"
    out = output_root(args)
    statuses = []
    for cell in cells:
        key = (cell["dataset_id"], cell["scene_id"])
        if key not in usable:
            print(f"SKIP: {cell['run_id']} (dataset unusable)")
            continue
        entry = ds.find_entry(registry, cell["dataset_id"])
        run_dir = runs_dir / cell["run_id"]
        run_dir.mkdir(parents=True, exist_ok=True)
        try:
            info = prepare_scene(entry, cell["scene_id"], bout(args) / "splits")
        except ds.DatasetError as exc:
            print(f"INVALID: {cell['run_id']}: {exc}")
            statuses.append(EXIT_INVALID_DATASET)
            continue
        views_file = run_dir / "views.heldout.txt"
        views_sha = leak.write_views_file(views_file, info["held_out"],
                                          note=f"{cell['run_id']} split "
                                               f"{info['fingerprint'][:12]}")
        config_path = REPO / "configs" / "default.yaml"
        subs = {"config": config_path.as_posix(), "profile": cell["profile"],
                "data": (REPO / entry["scene_roots"][cell["scene_id"]]).as_posix(),
                "output": out.as_posix(), "run_id": cell["run_id"],
                "views_file": views_file.as_posix()}
        cmd = build_command(template, subs)
        cfg_hash = harness_config_hash(cell["profile"], cell["method"], cell["ablation"],
                                       info["held_out"])
        print(f"[{cell['run_id']}] n_views={info['n_views']} held_out={info['n_held_out']} "
              f"-> {run_dir}")
        result = proc.run_pipeline(cmd, REPO, run_dir / "pipeline.log", env=run_env())
        exclusion = exclusion_report(out, info["held_out"], views_sha)
        usage_problems = exclusion["problems"]
        try:
            snap = snapshot.take_snapshot(out, run_dir / "artifacts",
                                          overwrite=args.overwrite_snapshot)
        except FileExistsError as exc:
            print(f"  snapshot already exists ({exc}); use --overwrite-snapshot")
            statuses.append(EXIT_INTERNAL)
            continue
        status, status_reason = proc.PIPELINE_EXIT_MEANING.get(
            result.exit_code, ("crash", f"undefined pipeline exit code {result.exit_code}"))
        final = finalcheck.check_final_contract(run_dir / "artifacts", snap["missing_required"])
        if status == "ok" and (snap["missing_required"] or usage_problems or not final["ok"]):
            status, status_reason = "invalid", "artifact/exclusion/final-contract violation"
        gates = structural_gates(result, snap, usage_problems, final)
        record = {
            "iteration": args.iteration, "run_id": cell["run_id"],
            "timestamp_utc": utc_now(), "cell": cell, "command": result.command,
            "git_commit": git("rev-parse", "HEAD"), "git_dirty": bool(git("status", "--porcelain")),
            "config_hash": cfg_hash, "config_path": config_path.as_posix(),
            "config_path_exists": config_path.exists(), "eval_version": eval_version(),
            "profile": cell["profile"], "method": cell["method"], "ablation": cell["ablation"],
            "dataset_id": cell["dataset_id"], "scene": cell["scene_id"],
            "scene_root": entry["scene_roots"][cell["scene_id"]],
            "split": {"fingerprint": info["fingerprint"], "n_views": info["n_views"],
                      "n_held_out": info["n_held_out"], "held_out": info["held_out"],
                      "split_path": info["split_path"].as_posix(), "layout": info["layout"],
                      "ignored": info["ignored"], "low_n": info["low_n"]},
            "views_file": {"path": views_file.as_posix(), "sha256": views_sha,
                           "n_excluded": len(info["held_out"]),
                           "names": info["held_out"],
                           "name_to_split_index": {image_name(rel): index
                                                   for index, rel, _role in info["rows"]}},
            "status": status, "status_reason": status_reason,
            "fail_stage": None if status == "ok" else "pipeline",
            "error_text": "" if result.exit_code == 0 else proc.tail(run_dir / "pipeline.log"),
            "pipeline": result.to_dict(),
            "contended": not result.contention.get("ok", True),
            "exclusion": {**exclusion, "views_file_sha256": views_sha},
            "snapshot": snap,
            "final_contract": final,
            "gates": gates,
            "metrics": {k: None for k in ("registered_pct", "reproj_mean_px", "mask_iou_mean",
                                          "contam_pct", "chamfer_l1_mm", "psnr_masked",
                                          "ssim_masked", "lpips_masked")},
            "metrics_reason": "not implemented until iteration 1 (PROTOCOL.md §11.1); "
                              "no number is inferred from artifacts",
        }
        (run_dir / "record.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
        append_history(bout(args) / "history.csv", {
            "iteration": args.iteration, "run_id": cell["run_id"],
            "timestamp_utc": record["timestamp_utc"], "git_commit": record["git_commit"],
            "git_dirty": record["git_dirty"], "config_hash": cfg_hash,
            "eval_version": record["eval_version"], "profile": cell["profile"],
            "method": cell["method"], "ablation": cell["ablation"],
            "dataset_id": cell["dataset_id"], "scene": cell["scene_id"],
            "split_fingerprint": info["fingerprint"], "n_views": info["n_views"],
            "n_held_out": info["n_held_out"], "seed": 0, "hw_fingerprint": hw_fingerprint(),
            "status": status, "contended": record["contended"],
            "pipeline_exit_code": result.exit_code, "views_file_sha256": views_sha,
            "snapshot_sha256": snap["digest"], "snapshot_dir": snap["snapshot_dir"],
            "runtime_s_total": result.wall_s, "peak_vram_mb": result.peak_vram_mb,
            "peak_vram_delta_mb": result.peak_vram_delta_mb, "peak_rss_mb": result.peak_rss_mb,
            "gates_passed": gates["passed"], "out_mb": round(snap["total_bytes"] / 2**20, 3),
            "notes": status,
        })
        print(f"  status={status} exit={result.exit_code} wall_s={result.wall_s} "
              f"snapshot={snap['digest'][:12]} files={snap['n_files']} "
              f"gates={gates['passed']}")
        for problem in usage_problems:
            print(f"  exclusion: {problem}")
        for problem in final["problems"]:
            print(f"  final contract: {problem}")
        statuses.append(_cell_exit(status, gates))
    if not statuses:
        return EXIT_NO_DATA
    return _aggregate_exit(statuses)


def _cell_exit(status: str, gates: dict) -> int:
    if status == "crash":
        return EXIT_CRASH
    if status in {"invalid", "blocked"}:
        return EXIT_GATE_FAILED
    return EXIT_GATE_FAILED if gates["failed"] else EXIT_OK


def _aggregate_exit(codes: list[int]) -> int:
    """Documented precedence: 2 -> 4 -> 3 -> 6 -> 5 -> 0 (PROTOCOL.md §11.3)."""
    for code in (EXIT_NO_DATA, EXIT_MISSING_DEP, EXIT_INVALID_DATASET, EXIT_CRASH,
                 EXIT_GATE_FAILED, EXIT_INTERNAL):
        if code in codes:
            return code
    return EXIT_OK


def exclusion_report(output_root: Path, excluded: list[str], views_sha: str | None) -> dict:
    """L1 in full: run_manifest usage + viewset.json + masks.json held-out rows (§3.3)."""
    usage, usage_notes = leak.read_usage(output_root)
    viewset = leak.read_viewset(output_root)
    masks = leak.read_mask_rows(output_root)
    viewset_problems, viewset_notes = leak.check_viewset(viewset, excluded, views_sha)
    problems = (leak.check_declared(usage, excluded)
                + viewset_problems
                + leak.check_mask_drop(masks, excluded))
    return {"unit": "image_name", "source": usage["source"], "problems": problems,
            "notes": usage_notes + viewset["notes"] + masks["notes"] + viewset_notes,
            "artifacts": {
                "run_manifest": usage["source"],
                "viewset": {"path": viewset["path"], "present": viewset["present"],
                            "excluded": viewset["excluded"],
                            "views_file_sha256": viewset["views_file_sha256"]},
                "masks": {"path": masks["path"], "present": masks["present"],
                          "rows": len(masks["rows"])},
            }}


def structural_gates(result, snap: dict, usage_problems: list[str], final: dict) -> dict:
    """Only gates computable without the iteration-1 evaluator. Numeric gates stay null."""
    g5 = not snap["missing_required"] and result.exit_code == 0
    g5b = bool(final.get("ok"))
    g13 = not usage_problems
    g12 = bool(snap["files"]) and len(snap.get("digest") or "") == 64
    failed = [name for name, ok in (("G5", g5), ("G5b", g5b), ("G12", g12), ("G13", g13)) if not ok]
    return {
        "G5_final_contract_complete": g5,
        "G5b_metadata_coherent": g5b,
        "G12_snapshot_and_resolution": g12,
        "G13_no_leakage_declared": g13,
        "numeric": {name: {"value": None, "reason": "iteration-1 evaluator not implemented"}
                    for name in NUMERIC_GATES},
        "passed": f"{4 - len(failed)}/4 structural",
        "failed": failed,
    }


FORCED_HONOURING = ("segment", "preprocess", "reconstruct", "isolate", "export")


def force_downstream_cmd(cmd: list[str]) -> list[str]:
    """Strip every `--force` then force the five honouring stages, never `cameras`.

    `cameras` must stay cached: the L3 run is meant to reuse the recorded SfM solution, and forcing it
    would either need the held-out images (which are locked) or re-register from scratch.
    """
    out = strip_force(cmd)
    for stage in FORCED_HONOURING:
        out += ["--force", stage]
    return out


def hash_geometry(root: Path) -> dict:
    """SHA-256 of the geometry artefacts present under `root` (flat tree or snapshot)."""
    pattern = re.compile(r"^(final/object\.(ply|glb)|reconstructions/[^/]+/(mesh|isolated_mesh)\.ply)$")
    result = {}
    for path in sorted(Path(root).rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(root).as_posix()
        if pattern.match(rel):
            result[rel] = snapshot.sha256_file(path)
    return result


def cmd_leakcheck(args: argparse.Namespace) -> int:
    """Run-scoped leak check: L1 from the run's snapshot, L3 on a rehydrated copy (R1/R3)."""
    run_dir = bout(args) / "runs" / args.run
    record_path = run_dir / "record.json"
    if not record_path.exists():
        return fail(EXIT_INVALID_DATASET, f"no record for run {args.run!r} ({record_path})")
    record = json.loads(record_path.read_text(encoding="utf-8"))
    excluded = record["split"]["held_out"]
    snap_dir = run_dir / "artifacts"
    report: dict = {"run_id": args.run, "timestamp_utc": utc_now(), "excluded": excluded,
                    "snapshot_dir": snap_dir.as_posix(), "checks": {}}
    exit_code = EXIT_OK

    # Integrity: the snapshot must still hash to the digest recorded for this run.
    recorded_digest = (record.get("snapshot") or {}).get("digest")
    actual_digest = snapshot.digest_of(snap_dir) if snap_dir.is_dir() else None
    verified, verify_problems = snapshot.verify(snap_dir, recorded_digest)
    integrity_ok = bool(verified and actual_digest == recorded_digest)
    report["checks"]["integrity"] = {"ok": integrity_ok, "recorded": recorded_digest,
                                     "actual": actual_digest, "problems": verify_problems}
    print(f"snapshot integrity: {'OK' if integrity_ok else 'FAIL'} "
          f"({(actual_digest or 'none')[:12]} vs recorded {(recorded_digest or 'none')[:12]})")
    if not integrity_ok:
        exit_code = EXIT_GATE_FAILED

    # L1 - what the pipeline declared, read from THIS run's snapshot, never the live tree (R3).
    exclusion = exclusion_report(snap_dir, excluded, record["views_file"]["sha256"])
    problems = exclusion["problems"]
    report["checks"]["L1_declared"] = {"ok": not problems, "problems": problems,
                                       "notes": exclusion["notes"],
                                       "source": exclusion["source"],
                                       "root": snap_dir.as_posix(),
                                       "artifacts": exclusion["artifacts"]}
    if problems:
        exit_code = EXIT_GATE_FAILED
    print(f"L1 declared usage: {'PASS' if not problems else 'FAIL'}")
    for problem in problems:
        print(f"  - {problem}")

    template = args.pipeline_cmd or DEFAULT_TEMPLATE
    root = REPO / record["scene_root"]
    config_path = REPO / "configs" / "default.yaml"

    # L2 - effectiveness control (opt-in): same snapshot, empty exclusion list, own working root.
    if args.with_effectiveness:
        control_dir = bout(args) / "leak_check" / args.run / "control"
        control_dir.mkdir(parents=True, exist_ok=True)
        control_root = leak.rehydrate(snap_dir, control_dir / "work")
        empty_views = control_dir / "views.none.txt"
        leak.write_views_file(empty_views, [], note="L2 effectiveness control: nothing excluded")
        subs = {"config": config_path.as_posix(), "profile": record["profile"],
                "data": root.as_posix(), "output": control_root.as_posix(),
                "run_id": args.run + "__l2", "views_file": empty_views.as_posix()}
        cmd = force_downstream_cmd(build_command(template, subs)) + ["--from", "segment",
                                                                    "--to", "export"]
        result = proc.run_pipeline(cmd, REPO, control_dir / "pipeline.log", env=run_env())
        before = geometry_hashes(record["snapshot"])
        after = hash_geometry(control_root)
        changed = before != after
        report["checks"]["L2_effective"] = {"ok": changed, "geometry_changed": changed,
                                            "before": before, "after": after,
                                            "exit_code": result.exit_code,
                                            "control_root": control_root.as_posix(),
                                            "note": "identical geometry with and without the "
                                                    "excluded views means exclusion had no effect "
                                                    "or the key is ignored"}
        print(f"L2 effectiveness: {'DIFFERS (wired)' if changed else 'IDENTICAL (suspicious)'}")
        if not changed:
            exit_code = EXIT_GATE_FAILED

    # L3 - decisive: rehydrate the run's snapshot, lock every excluded image and mask, force the five
    # honouring stages, and require that each of them actually executed (R1). A cache hit proves
    # nothing, so it fails rather than passes.
    work = bout(args) / "leak_check" / args.run / "work"
    leak.rehydrate(snap_dir, work)
    images = []
    for name in excluded:
        for candidate in (root / name, root / image_name(name)):
            if candidate.is_file():
                images.append(candidate)
                break
    mask_paths = [work / "masks" / (Path(image_name(n)).stem + ".png") for n in excluded]
    targets = images + [p for p in mask_paths if p.is_file()]
    log = bout(args) / "leak_check" / args.run / "l3_downstream.log"
    try:
        with leak.ExclusiveLocks(targets) as locks:
            subs = {"config": config_path.as_posix(), "profile": record["profile"],
                    "data": root.as_posix(), "output": work.as_posix(),
                    "run_id": args.run + "__l3", "views_file": record["views_file"]["path"]}
            cmd = force_downstream_cmd(build_command(template, subs)) + ["--from", "segment",
                                                                        "--to", "export"]
            result = proc.run_pipeline(cmd, REPO, log, env=run_env())
            tail = proc.tail(log, 40)
            signature = leak.read_error_signature(tail)
        stage_problems, stage_status = leak.check_stages_ran(work, leak.HONOURING_STAGES)
        leaked = result.exit_code != 0 and bool(signature)
        if leaked:
            verdict = "FAIL (read of excluded content)"
        elif stage_problems:
            verdict = "FAIL (a honouring stage did not execute)"
        elif result.exit_code != 0:
            verdict = "INCONCLUSIVE (non-zero exit, no read signature)"
        else:
            verdict = "PASS"
        report["checks"]["L3_no_read"] = {
            "ok": verdict == "PASS", "verdict": verdict, "locked_files": len(locks.locked),
            "work_root": work.as_posix(), "exit_code": result.exit_code,
            "read_signature": signature, "stage_problems": stage_problems,
            "stages": stage_status, "tail": tail, "command": result.command,
            "forced_stages": list(FORCED_HONOURING)}
        print(f"L3 no-read: {verdict} (locked {len(locks.locked)} files, exit {result.exit_code})")
        for problem in stage_problems:
            print(f"  - {problem}")
        if leaked or stage_problems:
            exit_code = EXIT_GATE_FAILED
        elif result.exit_code != 0:
            exit_code = EXIT_CRASH
    except leak.LockUnsupported as exc:
        report["checks"]["L3_no_read"] = {"ok": None, "verdict": "UNSUPPORTED", "reason": str(exc)}
        print(f"L3 no-read: UNSUPPORTED ({exc})")
        exit_code = EXIT_MISSING_DEP
    except OSError as exc:
        report["checks"]["L3_no_read"] = {"ok": None, "verdict": "LOCK_FAILED", "reason": str(exc)}
        print(f"L3 no-read: LOCK_FAILED ({exc})")
        exit_code = EXIT_MISSING_DEP

    out = bout(args) / "leak_check" / args.run / "leak.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"wrote {out}")
    return exit_code


def cmd_report(args: argparse.Namespace) -> int:
    runs_dir = bout(args) / "runs"
    records = []
    for path in sorted(runs_dir.glob(f"i{args.iteration}__*/record.json")):
        records.append(json.loads(path.read_text(encoding="utf-8")))
    if not records:
        return fail(EXIT_NO_DATA, f"SKIP: no results for iteration {args.iteration}")
    keys = ("dataset_id", "scene", "split", "profile", "eval_version", "hw_fingerprint")
    comparability = {k: sorted({json.dumps(r.get(k), sort_keys=True) for r in records}) for k in keys}
    payload = {"iteration": args.iteration, "generated_utc": utc_now(),
               "eval_version": eval_version(), "git_commit": git("rev-parse", "HEAD"),
               "comparability": comparability,
               "incomparable_keys": [k for k, v in comparability.items() if len(v) > 1],
               "runs": records,
               "metrics_note": "metrics are null until the iteration-1 evaluator exists"}
    dest = bout(args) / f"iter_{args.iteration}" / "bench.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"{'run_id':62s} {'status':9s} snapshot")
    for record in records:
        print(f"{record['run_id']:62s} {record['status']:9s} "
              f"{record['snapshot']['digest'][:12]}")
    if payload["incomparable_keys"]:
        print(f"INCOMPARABLE: differing keys {payload['incomparable_keys']} - no deltas will be "
              f"computed")
    print(f"wrote {dest} ({len(records)} runs)")
    return EXIT_OK


# --------------------------------------------------------------------------- cli


def main(argv: list[str] | None = None) -> int:
    class Parser(argparse.ArgumentParser):
        """Usage errors are harness errors (1), never the no-data code 2."""

        def error(self, message: str):
            self.print_usage(sys.stderr)
            raise SystemExit(fail(EXIT_INTERNAL, f"{self.prog}: {message}"))

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--registry", default=str(DEFAULT_REGISTRY),
                        help="dataset registry (default: benchmarks/datasets.json)")
    common.add_argument("--output-root", default=str(REPO / "output"),
                        help="root of the pipeline output tree (default: <repo>/output)")

    ap = Parser(prog="benchmarks/run.py", description=__doc__,
                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)

    sub.add_parser("discover", parents=[common],
                   help="list datasets/scenes, presence and validity")
    sub.add_parser("selfcheck", parents=[common],
                   help="hermetic checks: split, DTU layout, views-file, locks, snapshot, no-data")
    sub.add_parser("init-history", parents=[common],
                   help="create output/benchmarks/history.csv header if absent")
    history_parser = sub.choices["init-history"]
    history_parser.add_argument("--force", action="store_true",
                                help="rewrite the header if and only if the file has 0 data rows")

    p_prep = sub.add_parser("prepare", parents=[common], help="validate scenes, write split CSVs")
    p_prep.add_argument("--iteration", type=int, default=1)

    p_run = sub.add_parser("run", parents=[common], help="execute the §6 matrix")
    p_run.add_argument("--iteration", type=int, required=True)
    p_run.add_argument("--dataset")
    p_run.add_argument("--scene")
    p_run.add_argument("--method")
    p_run.add_argument("--profile")
    p_run.add_argument("--pipeline-cmd", help=f"template; default: {DEFAULT_TEMPLATE}")
    p_run.add_argument("--cell", type=int, help="run one §6 cell only (1..9)")
    p_run.add_argument("--dry-run", action="store_true")
    p_run.add_argument("--overwrite-snapshot", action="store_true")

    p_leak = sub.add_parser("leakcheck", parents=[common],
                            help="L1 declared / L2 effective / L3 no-read")
    p_leak.add_argument("--iteration", type=int, required=True)
    p_leak.add_argument("--run", required=True)
    p_leak.add_argument("--pipeline-cmd")
    p_leak.add_argument("--with-effectiveness", action="store_true",
                        help="also run the L2 control (a second full reconstruction)")

    p_rep = sub.add_parser("report", parents=[common], help="assemble iter_N/bench.json")
    p_rep.add_argument("--iteration", type=int, required=True)
    p_rep.add_argument("--delta-from", type=int)

    args = ap.parse_args(argv)
    handler = {"discover": cmd_discover, "selfcheck": cmd_selfcheck,
               "init-history": cmd_init_history, "prepare": cmd_prepare, "run": cmd_run,
               "report": cmd_report, "leakcheck": cmd_leakcheck}[args.command]
    try:
        return handler(args)
    except ds.DatasetError as exc:
        return fail(EXIT_INVALID_DATASET, f"DATASET {exc.code.upper()}: {exc}")
    except (OSError, ValueError, KeyError) as exc:
        return fail(EXIT_INTERNAL, f"HARNESS ERROR: {exc}")


if __name__ == "__main__":
    sys.exit(main())
