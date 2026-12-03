# Display postprocess: texture-gap fill and Laplacian smoothing

`scripts/postprocess_texture_smooth.py` reproduces the operation that turned the raw pipeline export
into the delivered display GLB. It is a **display-only** step: it does not reconstruct, does not add
measured geometry and does not change the evaluation.

| | input | output |
|---|---|---|
| file | `output/final/object_pipeline.glb` | `output/final/object.glb` |
| size | 5,895,512 B (5.90 MB) | 5,973,216 B (5.97 MB) |
| faces / components | 58,120 / 1 | 58,120 / 1 |
| vertices in the GLB | 173,761 | 173,761 |
| vertices after position welding | 29,062 | 29,062 |
| welded topology | watertight, 0 boundary edges, Euler 2 | unchanged |
| empty atlas texels | 52.56 % | 0.00 % |
| black faces (all three UV corners empty) | 1.16 % | 0.00 % |
| material | single-sided | `doubleSided` |
| geometry-only watertight file | `output/final/object_closed.ply` (1,569,551 B) | not modified by this script |

`object_closed.ply` is the pipeline's geometry-only verification artefact, not an output of this
script. It already carries the welded watertight mesh.

## What the script does

### 1. Fill empty atlas texels

- The embedded base-colour atlas is read from the GLB.
- A texel is **empty** when `R + G + B <= 35`. Pure black `(0, 0, 0)` is the atlas gutter; the small
  allowance also treats near-black gutter and shadow texels as empty. This is the threshold used for
  the delivered atlas (`--black-threshold`, default 35).
- For every empty texel, `scipy.ndimage.distance_transform_edt(~valid, return_indices=True)` finds the
  nearest non-empty texel, and its RGB value is copied.
- There is no blending, diffusion or learned inpainting: every filled texel is an **extrapolation of
  the nearest observed colour**.

**The texture in filled regions is inferred.** It is not recovered photographic detail, not a
measurement, and it cannot recover texture that no camera observed. Empty gutter texels far from any UV
island are also filled; that is harmless for rendering but is still inferred data.

### 2. Smooth the welded geometry

1. Vertices are welded by **exact position** (`numpy.unique` over the float64 positions). On the
   delivered mesh this maps 173,761 GLB vertices to **29,062 welded vertices**. Faces are remapped to
   the welded indices.
2. The welded mesh is smoothed with
   `trimesh.smoothing.filter_laplacian(..., lamb=0.3, iterations=2, volume_constraint=True)`.
   The volume constraint rescales about the centre of mass after each iteration; on the delivered mesh
   the volume is 1.346116 before and 1.346116 after.
3. The smoothed welded positions are mapped back to the original vertex order through the inverse
   index. Face indices, vertex count and the UV array are unchanged.

The welded geometry is **watertight**: 58,120 faces, 29,062 vertices, 0 boundary edges, 0 non-manifold
edges, 1 component, Euler characteristic 2. The smoothing changes vertex positions only; it does not
change topology. On the delivered mesh the displacement has a median of about 0.0035 units and a
maximum of about 0.123 units, which is why this is a display operation and not measured geometry.

### 3. Export

The material is marked `doubleSided`, the filled atlas is embedded in the GLB, and the mesh is written
with trimesh. `--texture-out` additionally writes the filled atlas as a PNG. The raw
`object_pipeline.glb` is never overwritten by the documented command; keep it for comparison.

## Run

```powershell
python scripts\postprocess_texture_smooth.py `
  --input output\final\object_pipeline.glb `
  --output output\final\object.glb `
  --texture-out output\final\object_texture_smooth.png `
  --smooth-iterations 2 --lamb 0.3
```

Flags:

| flag | meaning |
|---|---|
| `--input` | source GLB (required) |
| `--output` | destination GLB (required) |
| `--texture-out` | optional PNG of the filled atlas |
| `--smooth-iterations` | Laplacian iterations, default `2`; `0` disables smoothing |
| `--lamb` | diffusion step, default `0.3` |
| `--mesh` | geometry name when the GLB contains more than one mesh |
| `--black-threshold` | advanced: `R+G+B` value at or below which a texel is empty, default `35` |

The script prints, in order: input path; texture size and empty-texel fraction before/after; black-face
fraction before/after; welded vertex count, watertight flag, boundary and non-manifold edge counts and
Euler characteristic; smoothing parameters and volume before/after; the topology check; the written
paths; and the inferred/display-only statement. It exits non-zero with a clear message if the GLB has
no embedded texture, no valid texel, or more than one mesh without `--mesh`.

## Verification

`python -m py_compile scripts/postprocess_texture_smooth.py` passes. Running the script on the
delivered raw GLB reproduces the delivered display artefact: the filled atlas PNG is **byte-identical**
(same SHA-256, 1,799,192 B), the output GLB has the **same byte size** (5,973,216 B), the UVs and face
indices are identical, and positions agree to float32 precision (max difference 1.2e-7). The printed
topology line is `weld: 29,062 vertices (from 173,761), watertight=True, boundary_edges=0,
non_manifold_edges=0, euler=2`.

The script needs `numpy`, `scipy`, `trimesh` and `pillow`; these are base dependencies of the package
(`pip install -e ".[dev]"`). It does not import `obj3d` or any GPU stack.

## Watertight means welded

The GLB keeps one vertex per UV corner, so a viewer that calls `is_watertight` on the file as loaded
gets **false**. The welded geometry is watertight. This is the same distinction recorded in
`docs/RESULTS.md` and `docs/ARCHITECTURE.md` ("Watertight semantics"). If a consumer needs a file-level
watertight mesh, use `output/final/object_closed.ply`, not the GLB.

## What this script does not do

- It does not generate, hallucinate or reconstruct geometry; it only moves existing vertices.
- It does not close holes, remove the pedestal, isolate components or change the camera solution.
- It does not recover unseen texture; it only fills empty atlas texels from visible neighbours.
- It does not make the GLB file-level watertight; it preserves the welded topology.
- It does not change the pipeline artefacts or any evaluation number. `object_pipeline.glb` remains the
  raw result; `object.glb` is the display variant.

No absolute path is hard-coded. `output/` is gitignored, so the GLBs and textures are release
artefacts, not repository content.