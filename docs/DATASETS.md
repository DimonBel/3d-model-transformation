# Dataset feasibility: Egyptian artefacts and Indian lamps

Two public Kaggle object-detection datasets were tested with the same pipeline. Both are collections
of **independent single images**, not multi-view captures. Detection and segmentation can be measured
on them; a 3D reconstruction cannot be produced from them, and none was fabricated.

The two result files are:

- `benchmarks/results/kaggle_egyptian_detection.json`
- `benchmarks/results/indian_lamps_detection.json`

Both keep the provenance recorded by the run that produced them. The Egyptian file contained one
machine-specific absolute checkout path in `provenance.pipeline_repo`; it was replaced with the
non-path placeholder. All metrics, hashes, model ids and other provenance fields are unchanged.
The Indian file had no absolute path. The evaluation scripts named in the JSONs live in the
internal run checkout and are not part of this repository.

## Data and protocol

| | Egyptian artefacts | Indian lamps |
|---|---|---|
| dataset id | `kaggle_egyptian_artifacts` | `poona/traditional-indian-lamps-dataset` |
| images / boxes | 724 / 869, splits 506 / 144 / 74 | 500 / 962, train 400 / val 100 |
| split used here | test: **74 images / 89 boxes** | val: **100 images / 195 boxes** |
| classes | 3: pyramid, Tutankhamun mask, Nefertiti head | 5: clay diya, brass kuthuvilakku, Kamakshi vilakku, hanging thookku vilakku, panchamukhi aarti lamp |
| licence | CC BY-NC-SA 4.0 | CC BY 4.0 |
| capture type | independent images with boxes | independent images with boxes; 2D vector-style illustrations |

Detector: **Grounding DINO tiny** (`IDEA-Research/grounding-dino-tiny`, 172.25 M parameters),
**zero-shot** - the labels were never used to train or tune it. Settings: `box_threshold 0.25`,
`text_threshold 0.25`, `max_image_size 1024`, NMS 0.6, at most 20 candidates per image. Matching is
greedy one-to-one at **IoU 0.5**.

## Egyptian artefacts - detection

Test split, all candidates, IoU 0.5:

| class | prompt | GT | pred | TP | FP | FN | P | R | F1 | mean score (TP) | boxes/img |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| pyramid | `pyramid` | 28 | 105 | 28 | 77 | 0 | **0.267** | **1.000** | 0.421 | 0.724 | 1.42 |
| Tutankhamun mask | `mask of Tutankhamun` | 29 | 136 | 29 | 107 | 0 | **0.213** | **1.000** | 0.351 | 0.583 | 1.84 |
| Nefertiti head | `bust of Nefertiti` | 32 | 106 | 32 | 74 | 0 | **0.302** | **1.000** | 0.464 | 0.799 | 1.43 |
| **mean** | | **89** | **347** | **89** | **258** | **0** | **0.261** | **1.000** | **0.412** | | |

**Every ground-truth box is found** at IoU 0.5 (mean IoU of matches 0.92-0.95). Precision is low
because the detector emits 1.4-1.8 boxes per image while only about one object per image belongs to the
prompted class. Most false positives are **prompt confusion**, not background hallucination: 79 % of
pyramid FPs, 50 % of mask FPs and 68 % of bust FPs overlap a labelled box of a different class.

Top-1 per image (what the pipeline would carry forward as the target): pyramid P 0.257 / R 0.679;
mask P 0.378 / R 0.966; bust P 0.419 / R 0.969.

Identity and segmentation on the Nefertiti prompt: the identity stage accepted **2 / 74** images,
flagged 8 ambiguous and rejected 64 - correctly refusing to merge unrelated busts into one instance.
SAM 2.1 produced **2 clean masks**: stability 0.979 / 0.988, mask-vs-box IoU 0.950 / 0.963, no holes;
72 views were marked `absent`.

## Egyptian artefacts - 3D feasibility

Two hardlinked subsets were built from the training split, taking every image that contains the target
class. No data were copied and originals stayed untouched.

| subset | images | registered | fraction | components | mean reproj (registered) | points3d | track | distinct source frames | gate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| pyramid (class 0) | 30 | **6** | **20.0 %** | 1 | 0.3988 px | 1,369 | 3.78 | **3** | fail (< 50 %) |
| Nefertiti head (class 2) | 20 | **5** | **25.0 %** | 1 | 0.4190 px | 2,641 | 4.00 | **3** | fail (< 50 %) |

Cameras used the same profile as the 66-view Ignatius run: exhaustive matcher, `max_image_size 1600`,
`min_registered_fraction 0.5`. Both attempts exited with code 3 and
`registration below threshold: 20.0% < 0.5` / `25.0% < 0.5`. **No `reconstruct`, `isolate` or `export`
was run**; neither run root contains `reconstructions/`, `pointclouds/`, `isolate/` or `final/`.

The registered views are near-duplicates. The 6 registered pyramid views reduce to **3 distinct source
frames**; the 5 Nefertiti views likewise reduce to **3**. Three near-identical viewpoints cannot
triangulate a surface, and the low reprojection error among 6 or 5 views is the signature of a tiny,
duplicate-dominated camera set, not evidence of a good reconstruction.

Why the dataset cannot be a multi-view capture:

1. **Different objects.** Each image shows a different pyramid, mask or bust in a different scene,
   at a different distance and under different light. SfM needs one static scene observed repeatedly.
2. **No continuous viewpoint.** An orbit gives neighbouring cameras with overlapping fields of view and
   a usable baseline; these images are unrelated samples, not a camera trajectory.
3. **The only overlap is duplication.** Four of 30 and three of 20 images are near-duplicates, which is
   exactly what the 20-25 % registration reflects.
4. **Not even one object per image.** All 30 pyramid images and all 20 Nefertiti images also contain at
   least one other labelled class, so "the scene" is a composite, not one object over time.

## Indian lamps - detection

Validation split, all candidates, IoU 0.5:

| class | prompt | GT | P | R | F1 | AP50 |
|---|---|---:|---:|---:|---:|---:|
| clay diya | `clay oil lamp` | 41 | 0.080 | 0.463 | 0.137 | 0.038 |
| brass kuthuvilakku | `brass oil lamp` | 39 | 0.167 | 1.000 | 0.287 | 0.513 |
| Kamakshi vilakku | `ornate oil lamp` | 38 | 0.142 | 0.868 | 0.244 | 0.249 |
| hanging thookku vilakku | `hanging oil lamp` | 33 | 0.121 | 0.879 | 0.213 | 0.160 |
| panchamukhi aarti lamp | `five-wick oil lamp` | 44 | 0.128 | 0.659 | 0.215 | 0.094 |
| **macro** | | **195** | **0.128** | **0.774** | **0.219** | **0.211** |

The detector finds lamps but cannot name the fine-grained class. Treating any lamp box as a hit gives
**any-lamp precision 0.62-0.64 and recall 0.73-0.78** for every class. The best-F1 score thresholds are
also reported in the JSON for diagnosis only; they are label-tuned and are not a deployable row.

A post-hoc prompt-argmax diagnostic (pick the prompt with the highest score per ground-truth box) reaches
only **12.3 % accuracy over all 195 boxes** (15.4 % over the 156 boxes covered by any prompt), with one
class at 0/39. That is evidence that the five prompts are not separable to this detector; it is not a
detector result and should not be quoted as one.

## Indian lamps - 3D feasibility

A 30-image subset of class 1 (`brass_kuthuvilakku`) was built by a fixed rule: training split, rank by
the largest class-1 box area fraction, prefer images whose only box is class 1. Images were hardlinked;
originals were untouched.

| metric | value |
|---|---|
| input / registered | **30 / 4 (13.3 %)** |
| cameras / points3d | 1 camera with 4 images / **92 points** |
| mean reprojection error | 0.4464 px (4 registered views only) |
| mean track length | 3.21 |
| SIFT features per image | median 151 (22 of 30 images below 500) |
| exhaustive pairs | 435, of which 177 have verified matches |
| match-graph components (>= 15 inliers) | **3** components, sizes **18 / 6 / 6** |
| calibrated pairs | **0** |
| gate | registration 13.3 % < 50 % - **stop** |

The 4 registered images are not pHash duplicates, but they are not a coherent capture either: the
verified match graph splits into three components and COLMAP found **no calibrated image pair**. The
92-point reconstruction cannot support a surface. No `reconstruct`, `isolate` or `export` was run.

The images are **2D vector-style illustrations** of lamps, not photographs of one physical object from a
continuous orbit. That explains both signals: enough local texture for SIFT matches in places (177
verified pairs), but no consistent camera geometry (0 calibrated pairs, 3 components, 4/30 registered).

## Conclusion

Both datasets are useful **detection and segmentation test sets**:

- Egyptian: recall 1.0 with precision 0.21-0.30 at IoU 0.5 on 89 test boxes, zero-shot.
- Indian lamps: macro P 0.128 / R 0.774 / F1 0.219 / AP50 0.211; any-lamp P ~0.63 / R ~0.75.

Neither can produce a 3D model. A real multi-view capture needs roughly **40-80 photos in an orbit (or
video frames) with at least 60 % overlap around the object**; the Ignatius 66-view run is the proof that
this works (66/66 registered, 1.0983 px, one watertight 58,120-face mesh). If only one photo per object
exists, a generative single-image result (Hunyuan3D-class) can only be a **supplementary** result,
labelled "generated from one view" and never used as a measurement of the object.

No 3D output was fabricated for either dataset.

## Evidence and provenance

| file | contents |
|---|---|
| `benchmarks/results/kaggle_egyptian_detection.json` | per-class precision/recall/F1 (all candidates and top-1), FP breakdown, detector ids, test-list SHA-256, `three_d_feasibility` block |
| `benchmarks/results/indian_lamps_detection.json` | per-class precision/recall/F1/AP50, macro row, any-lamp confusion, prompt-argmax diagnostic, provenance |
| `benchmarks/results/iter1_p1_ignatius.{json,md}` | the real multi-view baseline used as the contrast |
| `benchmarks/results/iter2_coverage_watertight.{json,md}` | the 66-view baseline used as the contrast |

Dataset roots used by the runs were `datasets/egyptian_artifacts`, `datasets/indian_lamps`,
`datasets/egyptian_pyramids`, `datasets/egyptian_nefertiti` and `datasets/indian_lamps_3d`. These
directories are gitignored and are not part of the repository; the JSONs record their hashes and the
exact splits. The confidence thresholds, IoU matching rule and model ids are in each JSON under
`protocol` / `detector_params`.