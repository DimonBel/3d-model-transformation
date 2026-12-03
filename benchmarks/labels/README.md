# `benchmarks/labels/` — manual labels

These labels are the only ground truth available for the user's own scene (`data/<scene>/`), which
ships no GT geometry and no GT masks. They are **human annotations, not truth**: every metric computed
against them is reported as `PROXY` (see `benchmarks/PROTOCOL.md` §2.1 and §10.7).

## Hard rules

1. **Annotate before looking at pipeline output** for that iteration. Do not start from a pipeline mask,
   bounding box or identity assignment — that turns the metric into a self-fulfilling 1.0.
2. **Never reuse a pipeline artifact, even edited.** If a mask was produced by the pipeline, the view is
   excluded from GT, not "fixed up".
3. Every file records `annotator` and `datetime_utc`. A second annotator should spot-check ≥ 3 views per dataset.
4. Never fabricate a label for a view you could not interpret (heavy occlusion, motion blur, object
   absent). Mark it `occluded` or leave it out and say so — a missing label is honest, a guessed one is
   not.

## Layout

```
benchmarks/labels/<dataset_id>/
  target.json          the confirmed target object (schema below)
  identity.csv         per-view physical-instance labels (multi-instance datasets only)
  gt_masks/<view>.png  1-bit object mask, same basename as the image
  mask_manifest.csv    annotator/tool/area per mask
```

## `target.json`

Required keys (`run.py selfcheck` validates them):

| Key | Type | Rule |
|---|---|---|
| `dataset_id` | str | must match the directory name |
| `description_text` | str | the user's own words, verbatim |
| `category` | str | coarse category used by the detector |
| `manual_click` | object/null | `{image, x, y}` in original pixel coordinates, if the user clicked |
| `instance_id` | str/null | which instance is meant; **null while ambiguous** |
| `n_candidate_instances` | int | how many same-category instances are visible |
| `correct_physical_instance` | object | `{instance_id: human description}` for every candidate |
| `ambiguous` | bool | true when ≥ 2 candidates fit the description |
| `confirmed_by` | str | must be `user` — the benchmark never decides this |
| `confirmed_utc` | str | ISO-8601 UTC |
| `alternatives_considered` | list | instances rejected and why |

If `ambiguous` is true and `confirmed_by` is not `user`, scoring is blocked with
`identity: UNSCORABLE (ambiguous target)` — never 0%, never 100% (`PROTOCOL.md` §2.1).

## `identity.csv`

Header: `view,annotator,datetime_utc,instance_id,occluded,notes`

- `view` — filename exactly as in the dataset (relative path with `/` if in a subdirectory).
- `instance_id` — the label of the *physical* object at the target's position in that view. Use the
  same id across views for the same physical object, and different ids for different objects, even if
  they look alike. `absent` when the target is not visible; `unknown` when unreadable.
- Rows are **not** required for every view: identity consistency is computed over labelled views only
  (`n_labelled` is reported). Suggested coverage: every 2nd view, minimum 8 views.

## `mask_manifest.csv`

Header: `view,file,annotator,tool,class,area_px,occluded,datetime_utc`

- `tool` — the actual tool used (e.g. `gimp-2.10`, `labelme-5.2`). Name and version.
- `area_px` — must equal the nonzero pixel count of the mask; `run.py` checks this when it can.
- `occluded` — true if any part of the object is hidden behind something else in that view.

## Which views to annotate

Deterministic, from `PROTOCOL.md` §2.1: first, last, and every 4th of the sorted view list, capped at
8 views, always including held-out views if that fits within the cap. `prepare` prints the exact list.
