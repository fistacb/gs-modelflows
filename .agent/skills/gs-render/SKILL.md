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
