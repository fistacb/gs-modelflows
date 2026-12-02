---
name: gs-vfx
description: Procedural 3D Gaussian Splatting (3DGS) spatial VFX sequence generator (fireflies, embers, snow, falling leaves, rain, ground mist). Outputs loopable Z-up `.ply` particle sequences that composite natively inside `vork` with true 3D depth occlusion around characters and stages.
---

# gs-vfx — 3DGS Spatial Particle & Weather VFX

Pure Python (`numpy`) generator that emits loopable 3DGS `.ply` particle sequences (`vfx_0000.ply ...`) for direct multi-PLY compositing inside `vork_render.py`. Because particles live in real 3D space, they naturally pass both **in front of** and **behind** characters and props with true occlusion.

## Quick CLI Usage

```powershell
& "C:\Users\chiro\anaconda3\envs\PyTorch\python.exe" `
  "D:\gs-modelflows\skills\gs-vfx\scripts\generate_vfx_ply.py" `
  --effects fireflies embers mist `
  --out-dir "D:\3dgs-doll-poc\work\vfx_poc\night_vfx" `
  --frames 24 --fps 12 --count 80
```

## Supported Effects
- `fireflies`: Glowing warm gold/green core + translucent halo splats with 3D Lissajous drift & pulsing bioluminescence
- `embers`: Rising swirling orange-red campfire sparks with soft glow halo
- `snow`: Gentle drifting winter snowflakes
- `leaves`: Tumbling anisotropic green/autumn leaf splats (animated 3D quaternion rotation)
- `rain`: Vertically stretched translucent rain streaks
- `mist`: Low-hugging slow-drifting translucent ground fog puffs
