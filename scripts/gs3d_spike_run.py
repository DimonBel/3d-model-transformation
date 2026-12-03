"""Run the gs3d P3 spike with per-process VRAM/RSS accounting.

The upstream trainer logs ``gpu_mem_gb`` only on Apple MPS (``gs3d/trainer.py:35-36`` returns 0.0
elsewhere), and this machine's 4 GB card is shared with other runs, so total ``nvidia-smi`` usage
would not tell us what *this* process used. This wrapper therefore:

* patches ``gs3d.trainer.gpu_memory_gb`` to ``torch.cuda.max_memory_allocated(device)`` so the
  upstream ``log.csv`` column becomes meaningful on CUDA,
* samples the process's RSS (psutil) and its own VRAM (``nvidia-smi --query-compute-apps``) every
  2 s while training runs,
* refuses to start unless ``--min-free-mb`` VRAM is free (default 3000) so it cannot collide with
  the coverage run,
* writes ``stats.json`` next to the run with device, peak VRAM (torch + driver), peak RSS, step time,
  Gaussian count and the output paths.

Every default below is repository-relative. Nothing in the thesis repository is modified; the
patches live in this process only.

Usage (gs3d venv)::

    # readiness probe: builds the Trainer (object init + model on device), takes NO step
    third_party\\UTM_Thesis\\.venv-gs3d\\Scripts\\python.exe scripts\\gs3d_spike_run.py --probe

    # the actual spike (only when the GPU is free)
    third_party\\UTM_Thesis\\.venv-gs3d\\Scripts\\python.exe scripts\\gs3d_spike_run.py --run spike_2500
"""

from __future__ import annotations

import argparse
import json
import subprocess
import threading
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SPIKE_DIR = REPO_ROOT / "output" / "reconstructions" / "gaussian" / "gs3d_spike"
DEFAULT_SCENE = SPIKE_DIR / "ignatius20"
DEFAULT_CONFIG = REPO_ROOT / "configs" / "spikes" / "gs3d_spike.yaml"
DEFAULT_OUTPUT = SPIKE_DIR / "gs3d_outputs"


def _free_vram_mb() -> float | None:
    """Free VRAM reported by the driver.

    `torch.cuda.mem_get_info()` is **not** used: on Windows WDDM it can report more free memory
    than exists on the card (the driver allows oversubscription through shared system memory), so
    it hides a full GPU. nvidia-smi's `memory.free` is the number that actually protects a run.
    """
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10,
        ).stdout.strip().splitlines()
    except (OSError, subprocess.SubprocessError):
        return None
    try:
        return float(out[0])
    except (IndexError, ValueError):
        return None


def _gpu_total_used_mb() -> float | None:
    """Total VRAM the driver reports as used — the whole card, shared with other runs."""
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10,
        ).stdout.strip().splitlines()
    except (OSError, subprocess.SubprocessError):
        return None
    try:
        return float(out[0])
    except (IndexError, ValueError):
        return None


def _cuda_pids() -> set[int]:
    """PIDs the driver currently lists as CUDA compute processes (memory is [N/A] on WDDM)."""
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10,
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return set()
    return {int(p) for p in (line.strip() for line in out.splitlines()) if p.isdigit()}


class Sampler(threading.Thread):
    """RSS + whole-card VRAM sampler.

    Per-process VRAM is **not** obtainable on Windows WDDM: nvidia-smi lists our PID but reports
    `[N/A]` for used memory. The per-process VRAM figures therefore come from
    torch.cuda.max_memory_{allocated,reserved}; the card total is sampled only to show headroom.
    """

    def __init__(self, pid: int, interval_s: float = 2.0):
        super().__init__(daemon=True)
        self.pid, self.interval_s = pid, interval_s
        self.stop = threading.Event()
        self.peak_rss_mb = 0.0
        self.peak_gpu_used_mb = 0.0
        self.samples = 0
        self.listed_by_driver = False

    def run(self):
        import psutil

        proc = psutil.Process(self.pid)
        while not self.stop.is_set():
            try:
                self.peak_rss_mb = max(self.peak_rss_mb, proc.memory_info().rss / 2**20)
            except Exception:
                pass
            v = _gpu_total_used_mb()
            if v is not None:
                self.peak_gpu_used_mb = max(self.peak_gpu_used_mb, v)
            if not self.listed_by_driver and self.pid in _cuda_pids():
                self.listed_by_driver = True
            self.samples += 1
            self.stop.wait(self.interval_s)


def _free_mb() -> float:
    import torch

    return torch.cuda.mem_get_info()[0] / 2**20


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(DEFAULT_CONFIG))
    ap.add_argument("--scene", default=str(DEFAULT_SCENE))
    ap.add_argument("--output", default=str(DEFAULT_OUTPUT), help="gs3d --output root")
    ap.add_argument("--run", default="spike_2500")
    ap.add_argument("--probe", action="store_true", help="build the Trainer on the target device, take no step")
    ap.add_argument("--iterations", type=int, default=None, help="override train.iterations")
    ap.add_argument("--min-free-mb", type=float, default=3000.0,
                    help="abort unless at least this much VRAM is free (protects other GPU runs)")
    ap.add_argument("--no-export", action="store_true")
    ap.add_argument("-o", "--override", action="append", default=[], metavar="KEY=VALUE")
    args = ap.parse_args(argv)

    import torch

    try:
        import gs3d.trainer as gs3d_trainer
        from gs3d.config import load_config
        from gs3d.dataset import load_colmap_scene
    except ImportError:
        print("ERROR: run with third_party\\UTM_Thesis\\.venv-gs3d\\Scripts\\python.exe", flush=True)
        return 2

    cfg = load_config(args.config, args.override)
    if args.iterations is not None:
        cfg["train"]["iterations"] = args.iterations
        cfg["train"]["position_lr_max_steps"] = args.iterations
        cfg["train"]["save_iterations"] = [args.iterations]
        cfg["train"]["test_iterations"] = [args.iterations]
        cfg["densify"]["until_iter"] = max(cfg["densify"]["from_iter"], args.iterations // 2)

    scene_dir = Path(args.scene)
    if not (scene_dir / "sparse").exists() and not (scene_dir / "sparse" / "0").exists():
        print(f"ERROR: {scene_dir} has no sparse model; run scripts/gs3d_spike_prepare.py first", flush=True)
        return 2

    free = _free_vram_mb() if torch.cuda.is_available() else 0.0
    mem_get_info_free = round(torch.cuda.mem_get_info()[0] / 2**20, 1) if torch.cuda.is_available() else None
    if not args.probe and (free is None or free < args.min_free_mb):
        print(f"ERROR: only {free} MB VRAM free by nvidia-smi (< --min-free-mb {args.min_free_mb:.0f}); "
              f"another GPU job is running. Refusing to start.", flush=True)
        return 3

    device = gs3d_trainer.select_device(cfg["train"].get("device", "auto"))
    print(f"[spike] config={args.config} scene={scene_dir}", flush=True)
    print(f"[spike] train.device={cfg['train'].get('device')!r} -> {device}; "
          f"cuda_available={torch.cuda.is_available()}; free(nvidia-smi)={free} MB "
          f"(mem_get_info={mem_get_info_free} MB - WDDM lets this exceed the card, do not trust it)",
          flush=True)
    if device.type != "cuda":
        print("[spike] WARNING: target device is not CUDA - the run would be 10-40x slower", flush=True)

    t0 = time.time()
    scene = load_colmap_scene(scene_dir, cfg["data"]["max_side"], cfg["data"]["test_every"],
                              masks_dir=cfg["data"].get("masks_dir", "masks"))
    cache_mb = sum(c.image.numel() + (c.mask.numel() if c.mask is not None else 0) for c in scene.train) / 2**20
    print(f"[spike] {len(scene.train)} train / {len(scene.test)} test views at max_side "
          f"{cfg['data']['max_side']}; uint8 image+mask cache to device ~{cache_mb:.0f} MB", flush=True)

    out_root = Path(args.output)
    run_dir = out_root / scene_dir.name / args.run
    train_names_before = {c.name for c in scene.train}
    n_all_views = len(scene.all_cameras)
    trainer = gs3d_trainer.Trainer(cfg, scene, run_dir, verbose=True)

    params_on_cuda = all(p.device.type == "cuda" for p in trainer.model.params.values())
    print(f"[spike] trainer.device={trainer.device} model.device={trainer.model.device} "
          f"params_on_cuda={params_on_cuda} n_gaussians={len(trainer.model)} "
          f"backend={trainer.settings.backend} fp16={trainer.settings.dtype} "
          f"max_gaussians={cfg['mac']['max_gaussians']}", flush=True)

    probe = {
        "device": str(trainer.device),
        "params_on_cuda": params_on_cuda,
        "n_initial_gaussians": len(trainer.model),
        "n_train_views": len(scene.train),
        "n_test_views": len(scene.test),
        "n_views_total": n_all_views,
        "dropped_views": sorted(train_names_before - {c.name for c in scene.train}),
        "image_mask_cache_mb": round(cache_mb, 1),
        "backend": trainer.settings.backend,
        "dtype": str(trainer.settings.dtype),
        "max_gaussians": cfg["mac"]["max_gaussians"],
        "sh_degree": cfg["model"]["sh_degree"],
        "iterations": cfg["train"]["iterations"],
        "torch_allocated_mb_after_init": round(torch.cuda.memory_allocated(trainer.device) / 2**20, 1)
        if trainer.device.type == "cuda" else None,
        "torch_reserved_mb_after_init": round(torch.cuda.memory_reserved(trainer.device) / 2**20, 1)
        if trainer.device.type == "cuda" else None,
        "free_vram_mb_nvidia_smi": free,
        "free_vram_mb_mem_get_info": mem_get_info_free,
        "vram_note": ("nvidia-smi memory.free is authoritative; torch.cuda.mem_get_info reports more "
                      "free memory than the 4 GB card has (WDDM shared-memory oversubscription)"),
        "driver_used_mb_after_init": _gpu_total_used_mb(),
        "driver_lists_this_pid": __import__("os").getpid() in _cuda_pids(),
        "free_mb_after_init": _free_vram_mb(),
        "setup_seconds": round(time.time() - t0, 2),
        "torch": torch.__version__,
        "torch_cuda_for_build": torch.version.cuda,
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    }
    if args.probe:
        SPIKE_DIR.mkdir(parents=True, exist_ok=True)
        (SPIKE_DIR / "probe.json").write_text(json.dumps(probe, indent=2), encoding="utf-8")
        print("[spike] PROBE (no training step taken): " + json.dumps(probe, indent=2), flush=True)
        del trainer
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return 0

    # --- real run -------------------------------------------------------------------------
    import os

    from gs3d.trainer import gpu_memory_gb as _orig_mem

    def _cuda_mem(dev):
        if dev.type == "cuda":
            return torch.cuda.max_memory_allocated(dev) / 2**30
        return _orig_mem(dev)

    gs3d_trainer.gpu_memory_gb = _cuda_mem  # log.csv column becomes meaningful on CUDA

    sampler = Sampler(os.getpid())
    sampler.start()
    t_train = time.time()
    model = trainer.train()
    train_s = time.time() - t_train
    sampler.stop.set()
    sampler.join(timeout=10)

    stats = dict(probe)
    stats.update({
        "run_dir": str(run_dir),
        "train_seconds": round(train_s, 1),
        "ok": True,
        "peak_vram_torch_allocated_mb": round(torch.cuda.max_memory_allocated(trainer.device) / 2**20, 1)
        if trainer.device.type == "cuda" else None,
        "peak_vram_torch_reserved_mb": round(torch.cuda.max_memory_reserved(trainer.device) / 2**20, 1)
        if trainer.device.type == "cuda" else None,
        "peak_gpu_used_mb_whole_card": round(sampler.peak_gpu_used_mb, 1) if sampler.peak_gpu_used_mb else None,
        "vram_note": ("per-process VRAM from nvidia-smi is [N/A] on Windows WDDM; torch "
                      "max_memory_reserved is the per-process figure, the card total is shared"),
        "peak_rss_mb": round(sampler.peak_rss_mb, 1) if sampler.peak_rss_mb else None,
        "samples": sampler.samples,
        "final_gaussians": len(model),
        "checkpoint": str(run_dir / "ckpt" / f"ckpt_{cfg['train']['iterations']}.pt"),
        "splat_ply": str(run_dir / "point_cloud" / f"iteration_{cfg['train']['iterations']}" / "point_cloud.ply"),
        "log_csv": str(run_dir / "log.csv"),
    })

    if not args.no_export:
        from gs3d import cli as gs3d_cli

        argv_export = ["export", "--config", args.config,
                       "--ply", stats["splat_ply"],
                       "--out", str(run_dir / "point_cloud.ply"),
                       "--scene", str(scene_dir)]
        for o in args.override:
            argv_export += ["-o", o]
        t_exp = time.time()
        try:
            gs3d_cli.main(argv_export)
            stats["export_ply"] = str(run_dir / "point_cloud.ply")
            stats["export_seconds"] = round(time.time() - t_exp, 1)
        except Exception as e:  # noqa: BLE001 - record, never hide
            stats["export_error"] = f"{type(e).__name__}: {e}"

    stats["n_gaussians_exported"] = _count_ply_vertices(Path(stats.get("export_ply", stats["splat_ply"]))) \
        if Path(stats.get("export_ply", stats["splat_ply"])).exists() else None
    SPIKE_DIR.mkdir(parents=True, exist_ok=True)
    (SPIKE_DIR / "stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    if run_dir.exists():
        # per-run copy, so a later run cannot overwrite the evidence of an earlier one
        (run_dir / "stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print("[spike] " + json.dumps(stats, indent=2), flush=True)
    return 0


def _count_ply_vertices(path: Path) -> int | None:
    try:
        with open(path, "rb") as f:
            for _ in range(50):
                line = f.readline()
                if line.startswith(b"element vertex"):
                    return int(line.split()[-1])
                if line == b"end_header\n" or not line:
                    break
    except OSError:
        return None
    return None


if __name__ == "__main__":
    raise SystemExit(main())
