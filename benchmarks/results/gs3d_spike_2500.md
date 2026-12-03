# P3 - gs3d 2,500-iteration spike on a 4 GB card

**What this is.** A measured CUDA run of the thesis `gs3d` Gaussian-splatting implementation on the
20-view Ignatius scene, published as a P3 fidelity comparison. It is **not** a mesh result and not
the deliverable. The harness is `scripts/gs3d_spike_prepare.py` + `scripts/gs3d_spike_run.py`,
the config is `configs/spikes/gs3d_spike.yaml`, and the decision note is
`docs/reconstruction/gs3d_spike.md`.

**Verdict in one line.** `gs3d` fits the 4 GB GTX 1650 SUPER (1,374 MB reserved, 1,897 MB on the
whole card), finishes 2,500 iterations in 971 s with 114,969 exported Gaussians and held-out
PSNR 28.12 / SSIM 0.899, and produces **no mesh** - so P1 remains the deliverable.

## Measurement conditions

| | |
|---|---|
| GPU | NVIDIA GeForce GTX 1650 SUPER, 4,096 MB |
| device | `cuda:0` (requested `cuda`; model parameters on CUDA) |
| software | Python 3.12.10, torch 2.9.1+cu126, gs3d 0.1.0 editable |
| gs3d commit | `d85e628886d60a3696741bb12af13a890e3ef953` |
| scene | 20 Ignatius views, 17 train / 3 held out (`test_every: 8`) |
| scene model | undistorted PINHOLE, 19,184 points, extent 6.197 |
| config | 480 px long side, SH degree 1, 2,500 iterations, 200k cap, fp16 alpha, object mode |
| measurement | `scripts/gs3d_spike_run.py` (torch allocator stats + RSS/VRAM sampler + per-run `stats.json`) |

## Measured numbers

| metric | value |
|---|---|
| **peak torch VRAM** | **1,374 MB reserved / 292.9 MB allocated** |
| **peak whole-card VRAM** | **1,897 MB** of 4,096 MB (sampled) |
| **train wall clock** | **971.0 s** (16.2 min); 0.51 s/it steady at 116k Gaussians |
| export | 2.1 s |
| **Gaussians** | 1,910 initial -> **116,313** before export -> **114,969** exported |
| densification cap | 200,000 (not reached; growth stopped at `until_iter`) |
| **held-out PSNR / SSIM (object)** | **28.12 dB / 0.899** (3 views never trained) |
| all-views PSNR / SSIM (object) | 30.51 dB / 0.909 (in-sample) |
| peak RSS | 1,599.7 MB |
| OOM | **no** |

The held-out metrics are a **photometric proxy** on 3 of 20 views, not a geometry measurement.
Full-frame PSNR/SSIM (11.02 / 0.29) is meaningless here because the render uses a gray backdrop
while the source images contain the real background.

`gs3d export` applied opacity pruning (116,313 -> 115,069), outlier removal (-> 114,969) and the
mask-support vote (kept all 116,313 before the other two steps). `max_per_tile` clipped a few tile
lists in 546/2,500 iterations (<= 6 tiles per step), which is the upstream documented, benign
farthest-Gaussian drop; it never truncated a whole step.

## Outputs (not committed)

All paths are relative to the repository root. `output/` is gitignored.

```text
output/reconstructions/gaussian/gs3d_spike/
  ready.json                                     scene verification
  ignatius20/                                    undistorted images, PINHOLE model, masks
  gs3d_outputs/ignatius20/spike_2500/
    point_cloud.ply                              exported splat (114,969)
    point_cloud/iteration_2500/point_cloud.ply   pre-prune splat (116,313)
    ckpt/ckpt_2500.pt                            checkpoint
    log.csv                                      per-iteration log
    stats.json                                   this run's device/VRAM/RSS/time record
    test/iteration_2500/                         held-out renders + metrics
    renders_all/                                 20 view renders
    turntable/                                   120 turntable frames
```

No weights, renders, datasets or thesis source are committed. The repository contains only the two
harness scripts, the spike config, this record and the decision note.

## What this proves and what it does not

**Proves:** the thesis Gaussian trainer runs on a 4 GB consumer card in CUDA mode; its measured
memory and step time at 116k Gaussians; object-mode masking works with obj3d's SAM 2.1 masks; the
splat reaches a plausible appearance on held-out views.

**Does not prove:** geometry, completeness, scale, texture coordinates, or any Chamfer/F-score/
normal comparison. There is no mesher in `gs3d` (`marching`, `poisson`, `TSDF`, `open3d`,
`trimesh` and `obj`/`gltf` are absent from `gs3d/*.py`). A splat is a radiance field, so it cannot
be ranked against the P1 mesh on the same surface metric. Turntable viewpoints outside the 20-view
arc dissolve into blobs and floaters: the splat interpolates appearance, it does not constrain a
surface.

## Decisions recorded

1. **P1 remains the default.** The acceptance criterion is a textured mesh; `gs3d` cannot produce
   one. P3 stays an experimental appearance comparison.
2. **gsplat is blocked by the toolchain, not by Python.** `gsplat 1.5.3` ships a `py3-none-any`
   wheel containing `csrc/*.cu`; `_backend.py` looks for `CUDA_HOME/bin/nvcc`, falls back to
   `nvcc` on `PATH` and JIT-compiles. This machine has no `nvcc`, no CUDA toolkit and no host
   compiler. gsplat is also a rasteriser, not an isolation pipeline.
3. **Hunyuan3D is excluded.** 10 GB (shape) / 21 GB (texture) / 29 GB (both) VRAM against a 4 GB
   card; ~7.4 GB shape + ~7 GB texture weights (over the 5 GB threshold); the Tencent Hunyuan
   Community Licence explicitly does not apply in the EU, UK and South Korea; and it is
   generative, so it could only ever be a supplementary result.
4. **2,500 iterations is the measured length**, the upstream object-mode reference, not the
   7,000-iteration option. At 0.51 s/it, 7,000 would be ~45-70 min (estimate) and would still
   produce only splats.

## Reproduce

```powershell
# 1. install (see docs/reconstruction/gs3d_spike.md)
# 2. prepare the scene (CPU only)
third_party\UTM_Thesis\.venv-gs3d\Scripts\python.exe scripts\gs3d_spike_prepare.py

# 3. the measured run
third_party\UTM_Thesis\.venv-gs3d\Scripts\python.exe scripts\gs3d_spike_run.py `
  --config configs/spikes/gs3d_spike.yaml `
  --scene output\reconstructions\gaussian\gs3d_spike\ignatius20 `
  --run spike_2500 --iterations 2500
```

The wrapper refuses to start with less than 3,000 MB free VRAM (`nvidia-smi memory.free` is
authoritative on Windows WDDM; `torch.cuda.mem_get_info` can over-report free memory). It writes
`stats.json` next to the run and re-runs `gs3d export` after training.

## Not measured

- Chamfer distance, F-score, completeness, normal consistency: no ground-truth mesh for Ignatius.
- Surface/topology metrics: `gs3d` produces no mesh.
- Held-out silhouette IoU: not measured; the run's own log reports `psnr_object`/`ssim_object`
  only.
- 200k-Gaussian memory or step time: densification stopped at 116,313 in this run, so the cap is
  an extrapolation.
- Determinism: upstream does not call `torch.use_deterministic_algorithms`.