---
name: gs-audio
description: Procedural and sample-hybrid spatial ambient & footstep audio generator for 3DGS videos. Generates 48 kHz stereo WAV files from a scene JSON spec (wind, campfire, rain, river, cave_drone, room_tone, multi-surface walk trajectories with stereo panning/distance attenuation/reverb, and optional CC0 one-shot sample overlays).
---

# gs-audio — Spatial Ambient & Footstep Generator

Pure Python (`numpy` + `scipy.signal`) 48 kHz stereo audio engine designed for Claude's script-driven video pipeline and `gs-stage` walkthroughs.

## Quick CLI Usage

```powershell
& "C:\Users\chiro\anaconda3\envs\PyTorch\python.exe" `
  "D:\gs-modelflows\skills\gs-audio\scripts\render_scene_audio.py" `
  --spec "scene_audio.json" `
  --out "scene_ambience_sfx.wav" `
  --sample-dir "D:\sfx_samples"
```

## Scene JSON Schema

```json
{
  "duration_sec": 10.0,
  "sample_rate": 48000,
  "reverb": "forest",
  "seed": 42,
  "ambience": [
    {"type": "wind", "strength": 0.65, "gust_peaks": [4.5], "leaf_rustle": 0.7},
    {"type": "campfire", "strength": 0.55, "pan": 0.55}
  ],
  "walks": [
    {
      "start_sec": 0.4,
      "end_sec": 9.2,
      "cadence_sec": 0.58,
      "surface": [
        {"until": 3.5, "surface": "stone"},
        {"until": 6.5, "surface": "gravel"},
        {"until": 10.0, "surface": "grass"}
      ],
      "pan_start": -0.7,
      "pan_end": 0.5,
      "dist_start": 1.4,
      "dist_end": 1.0,
      "velocity": 0.9
    }
  ],
  "events": [
    {"t": 5.0, "type": "footstep", "surface": "water", "pan": 0.0, "dist": 1.0, "gain": 0.9}
  ]
}
```

### Supported Types
- **Ambience**: `wind`, `campfire`, `rain`, `river`, `cave_drone`, `room_tone`
- **Footstep Surfaces**: `stone`, `wood`, `gravel`, `grass`, `water` (auto-overridden if `footstep_<surface>*.wav` exists in `--sample-dir`)
- **Reverb Presets**: `none`, `outdoor`, `forest`, `room`, `stone`, `cave`
