---
name: gs-prop-modeling
description: Generate or revise static 3D Gaussian Splatting props on CPU from descriptions or reference art. Use for small scenery, furniture, lanterns, crates, barrels, 小物, 道具 and gs-stage v1_prop assets.
---

# Procedural props

1. Identify the silhouette, front, real-world height and materials. Infer missing dimensions from proportions and state assumptions. Preserve accepted dimensions and part ids on revisions.
2. Pick the nearest example (lantern for curved profiles and handles, crate for joinery, barrel for rings). Copy its JSON into the project work directory and edit it using [recipe fields](references/design.md). Build large masses first, then details. Do not modify bundled examples.
3. Run from the repository root, or replace the skill path with the installed folder.

```sh
python -m pip install -r skills/gs-prop-modeling/requirements.txt
python -B skills/gs-prop-modeling/scripts/build_prop.py skills/gs-prop-modeling/examples/lantern.json work/props/lantern
```

4. Check v1_prop/preview.png (front, 35°, right, 155°) for gaps, intersections, readable details and contact with the ground. Compare dimensions_m in meta.json to the intended size. The CPU preview uses lit disks. Actual Gaussian blending and stage grading differ. Correct the recipe and build into a fresh directory if necessary.
5. Deliver the v1_prop directory including prop.ply, meta.json, recipe.json and preview.png. For gs-stage set --props-root work/props and use {"asset":"lantern","x":0,"y":0,"layer":"ground"} in frame.props. Set max_splats per placement to preserve high detail (default 22000). No rig, training or GPU required.
