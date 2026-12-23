---
name: gs-render
description: Render Gaussian Splat PLY or gs-character-rig v1 assets on CPU. Use for PNG previews, transparent character renders, 360-degree turntables, or MP4 motion tests with bones, expression keys, camera movement and optional wind.
---

# GS Render

Use scripts/render.py from this skill. Run from the skill directory with absolute asset paths or adjust the paths below. Install Python dependencies with `python -m pip install -r requirements.txt`. Physics also needs Node.js.

1. Select a Z-up, front -Y Gaussian PLY for static geometry or a complete gs-character-rig v1 directory for poses and expressions. This orthographic preview targets isotropic splats and DC color. Do not use it to judge directional SH shading or anisotropic detail.
2. Choose a new output path. Render a still first when framing is uncertain. Only PNG supports transparency.
3. For a full rotation use turntable. For timed controls read [motion](references/motion.md) and adapt [greeting](examples/greeting.json) to the available bones and expressions.

```sh
python scripts/render.py still model.ply front.png --background transparent --size 864 1080
python scripts/render.py turntable build/v1 spin.mp4 --pose pose.json --seconds 8 --fps 24
python scripts/render.py motion build/v1 clip.mp4 --motion examples/greeting.json --physics build/physics --scene build/physics/gust.json
```

Use even video dimensions. Check decoded duration and frame count, then inspect the start, extremes and end for clipping, holes and unwanted motion. Check side and rear views for a turntable. Keep framing fixed unless the requested shot calls for camera movement. If cropped, reduce zoom or adjust pan. Preserve the source rig and PLY.

## Optional reflections

Use `--reflect` to infer materials from English part names in v1 or static.ply with sibling parts.json. The default render stays unchanged. For a standalone PLY the single part is called model. Add `--materials examples/materials.json` after adapting IDs, or `--environment studio.jpg` for a 2:1 equirectangular RGB reflection map. Either flag enables reflection automatically.

The light vector points toward the source in world coordinates (X right, -Y front, Z up). Intensity ranges from 0 to 10. Each parts entry overrides the design material, then the global default, then name inference. Choose matte, cloth, leather, metal, eye, water or glass. A material can also be an object with preset and optional specular, roughness, fresnel and opacity multiplier, each 0 to 1. For instance use `{"default":"metal"}` for a standalone metal prop.

Parts built by gs-character-modeling with a metal look carry their exact surface directions and the strength of their painted reflections. For them the renderer removes the painted bands first, then mirrors a built-in studio (or the --environment map) in the metal's own color, so light is not counted twice and highlights move with the camera and the pose. Without a reflection flag, or in another viewer, the painted bands stay as the fallback. Rebuild older models to get this; until then they use the generic highlights.

Check glints at multiple angles. For other parts, local PCA planes follow deformation using rest neighbors. These are stylized highlights, grazing reflections and optional environment lookup, without scene ray tracing or refraction. Painted details in the same part share a material. Preserve painted shading by reducing specular or using matte.
