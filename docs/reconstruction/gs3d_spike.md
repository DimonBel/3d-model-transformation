# gs3d Gaussian spike (P3)

**Status:** experiment, not the deliverable. The P1 photogrammetry backend still produces the
shipped `output/final/object.glb`; `gs3d` is published here only as a splat-fidelity comparison.

`gs3d` (the thesis Gaussian-splatting implementation at `DimonBel/UTM_Thesis` @ `d85e628`,
package `3d_gaussian/`) was installed in an isolated venv, pointed at 20 Ignatius views and trained
on the 4 GB GTX 1650 SUPER. It fits and runs, but it has **no mesher**: the output is a Gaussian
field (`point_cloud.ply`) plus renders, not a textured mesh. It cannot satisfy the P1 acceptance
criterion (a watertight, textured, isolated mesh). The measured numbers are in
`benchmarks/results/gs3d_spike_2500.{json,md}`.

## Install (isolated `.venv-gs3d`)

The separately maintained thesis repository is cloned under `third_party/UTM_Thesis`, which is
gitignored. No thesis source, weight, render or dataset is committed to this repository.

```powershell
gh repo clone DimonBel/UTM_Thesis third_party/UTM_Thesis
# pin the audited commit
git -C third_party/UTM_Thesis checkout d85e628886d60a3696741bb12af13a890e3ef953

py -3.12 -m venv third_party\UTM_Thesis\.venv-gs3d
third_party\UTM_Thesis\.venv-gs3d\Scripts\python.exe -m pip install -U pip
third_party\UTM_Thesis\.venv-gs3d\Scripts\python.exe -m pip install "torch==2.9.1+cu126" --extra-index-url https://download.pytorch.org/whl/cu126
third_party\UTM_Thesis\.venv-gs3d\Scripts\python.exe -m pip install -e third_party\UTM_Thesis\3d_gaussian
third_party\UTM_Thesis\.venv-gs3d\Scripts\python.exe -m pip install psutil
```

`gs3d` defaults `train.device` to `auto`, and its `select_device("auto")` returns **CPU** on a
non-Apple machine (`gs3d/trainer.py:24-27`). The spike config therefore sets `train.device: cuda`
explicitly.

## Prepare the scene (CPU only)

```powershell
third_party\UTM_Thesis\.venv-gs3d\Scripts\python.exe scripts\gs3d_spike_prepare.py
```

Defaults are repository-relative and can be overridden with `--camera-model`, `--images`, `--masks`
and `--scene`:

| input | default |
|---|---|
| COLMAP model | `output/iter1c_tune/cameras/sparse/0` (OPENCV, zero distortion) |
| images | `datasets/ignatius/images` (20 contiguous views) |
| masks | `output/iter1c_tune/masks` (obj3d SAM 2.1, `255 = object`) |
| scene | `output/reconstructions/gaussian/gs3d_spike/ignatius20` |

`gs3d` accepts PINHOLE cameras only, so the script runs COLMAP `image_undistorter`, imports the
obj3d masks through gs3d's own importer and writes `ready.json` with the verification (20 PINHOLE
cameras, 19,184 points, 17 train / 3 test views, 20 masks, extent 6.197). The undistortion is
geometrically a no-op because the distortion coefficients are zero; it is still required by the
camera-model check.

## Run the measured spike

```powershell
third_party\UTM_Thesis\.venv-gs3d\Scripts\python.exe scripts\gs3d_spike_run.py `
  --config configs/spikes/gs3d_spike.yaml `
  --scene output\reconstructions\gaussian\gs3d_spike\ignatius20 `
  --run spike_2500 --iterations 2500
```

The wrapper refuses to start unless `nvidia-smi` reports at least 3,000 MB free, samples RSS and
whole-card VRAM, patches the upstream CUDA memory log, writes `stats.json` per run and runs
`gs3d export` (opacity, outlier and mask-support pruning). The config is 480 px long side, SH
degree 1, 2,500 iterations, a 200k Gaussian cap, fp16 alpha and object mode.

## Measured result (GTX 1650 SUPER, 4 GB)

| | |
|---|---|
| device | `cuda:0`; model parameters on CUDA; backend `torch`; fp16 alpha |
| peak VRAM | **1,374 MB torch reserved / 292.9 MB allocated**; **1,897 MB whole card** |
| wall clock | **971 s** train (0.51 s/it steady) + 2.1 s export |
| Gaussians | 1,910 initial -> 116,313 before export -> **114,969 exported** (200,000 cap not reached) |
| held-out metrics (3 views, never trained) | **PSNR 28.12 dB / SSIM 0.899** |
| OOM | **none** |
| peak RSS | 1,599.7 MB |

The held-out views are 3 of 20, so PSNR/SSIM are **appearance proxies**, not geometry. The run
produces `point_cloud.ply`, a checkpoint, per-view renders and a turntable; these live under
`output/reconstructions/gaussian/gs3d_spike/` and are **not committed**.

## Decision

1. **gs3d fits 4 GB and runs on CUDA.** 1.37 GB reserved at 116k Gaussians leaves headroom; the
   200k cap is an extrapolation (~2.0-2.4 GB), not a measured point.
2. **No mesher, so it is not the deliverable.** `gs3d` has no marching-cubes/Poisson/TSDF stage and
   writes no mesh or texture atlas. P1 (COLMAP -> mesh -> GLB) remains the default; a P3 output
   would still need the P2 extractor.
3. **gsplat is blocked by the toolchain.** Its `py3-none-any` wheel ships CUDA sources and
   JIT-compiles on import; this machine has no `nvcc`, no CUDA toolkit and no host compiler. It is
   also a rasteriser, not an object-isolation pipeline.
4. **Hunyuan3D is excluded.** Its 10/21/29 GB VRAM requirements exceed the 4 GB card, the weights
   exceed the 5 GB no-questions threshold, the Tencent Community Licence does not apply in the
   EU/UK/South Korea, and it is generative (a plausible object, not a measurement).

## Caveats

- Only 20 views (17 train / 3 held out); PSNR/SSIM are noisy proxies.
- Renders are 480x270; edges are soft, and turntable viewpoints outside the capture arc show blobs
  and floaters. The splat interpolates appearance; it does not constrain a surface.
- Object initialisation kept 1,910 of 19,184 SfM points (10 %), because the SAM2 masks are tighter
  than the author's rembg masks.
- `plyfile` (used only by the isolated spike venv) is GPL-3.0+; the obj3d runtime never imports it.

## Reproduce and check

```powershell
python -m py_compile scripts\gs3d_spike_prepare.py scripts\gs3d_spike_run.py
python -m benchmarks.run selfcheck
```

The measurement record is `benchmarks/results/gs3d_spike_2500.json` (machine-readable) and
`benchmarks/results/gs3d_spike_2500.md` (narrative).
