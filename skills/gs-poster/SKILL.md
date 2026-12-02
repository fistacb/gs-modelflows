---
name: gs-poster
description: Automatic 3DGS video thumbnail (16:9) and vertical character reveal card (3:4) generator using `vork` color + 16-bit depth maps for depth-aware bokeh blur, silhouette rim glow, gradient scrims, and clean typography.
---

# gs-poster — 3DGS Thumbnail & Character Reveal Card Generator

Generates polished 16:9 YouTube/video thumbnails (`--layout thumbnail`, `1280×720`) and 3:4 collector-style character cards (`--layout card`, `1024×1360`) directly from any 3DGS `.ply` (optionally composited with `gs-vfx` particles or stages) using `vork` 16-bit depth-aware bokeh.

## Quick CLI Usage

```powershell
& "C:\Users\chiro\anaconda3\envs\PyTorch\python.exe" `
  "D:\gs-modelflows\skills\gs-poster\scripts\render_poster.py" `
  --ply "D:\3dgs-doll-poc\work\vfx_poc\olson_moonlight.ply" `
  --extra-plys "D:\3dgs-doll-poc\work\vfx_poc\vfx_seq_clean\vfx_0006.ply" `
  --layout thumbnail `
  --title "森の守護者 オルソン" `
  --subtitle "3DGS × 空間エフェクト 自動レンダリング" `
  --tag "EPISODE 01" `
  --out "olson_thumbnail.png"
```
