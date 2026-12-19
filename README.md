English | [日本語](README.ja.md)

# gs-modelflows

Build **3D Gaussian Splatting (3DGS)** characters from reference art with Antigravity, Claude Code, or OpenAI Codex. Start with **[gs-character-modeling](skills/gs-character-modeling/SKILL.md)** for humanoids or **[gs-mascot-modeling](skills/gs-mascot-modeling/SKILL.md)** for mascots. Both build models locally on a **CPU**.

[Character and mascot examples](#character-and-mascot-examples)

<p align="center">
  <img src="docs/assets/showcase/29_rose_lowpoly_weapon_battle.gif" width="720" alt="Same 3DGS character exported as synchronized HD-2D game sprites and a 10k rigged low-poly 3D GLB" />
</p>

## Choose a modeling skill

| Reference and goal | Recommended skill | Output |
| --- | --- | --- |
| A humanoid illustration or turnaround with distinct hair, clothing, and accessories | [`gs-character-modeling`](skills/gs-character-modeling/SKILL.md) | A layered `static.ply` and a `parts.json` map for editing individual parts |
| A stylized creature, plush toy, or mascot with a simple silhouette | [`gs-mascot-modeling`](skills/gs-mascot-modeling/SKILL.md) | Static and rigged PLY files, a preview, and a geometry review report |

Choose by structure. A small witch with layered clothing fits the character skill. A round bird with movable wings fits the mascot skill. Each skill works independently and uses the same [shared geometry and PLY code](shared/).

### Start with reference art

Open this repository in your coding agent, attach the artwork, and use one of these prompts. A side view helps establish depth. A back view helps place details hidden from the front.

**Humanoid**
> Use `skills/gs-character-modeling/SKILL.md` to build a static 3DGS model from the attached art. Preserve the front view and check the result from the front, side, and back.

**Mascot**
> Use `skills/gs-mascot-modeling/SKILL.md` to model the attached mascot. Check its silhouette from several angles and show a short rig test.

The agent interprets the artwork and prepares a design JSON with measured sections and parts. The Python builders take that JSON as input. For a humanoid, each cross-section sets the width and depth of a part at a given height. The builder interpolates between sections and places overlapping 3D Gaussians along the surface. Clothing, hair, and the underlying body occupy separate ranges of splats in one PLY. The mascot builder also supports simple rounded parts. See the [character design format](skills/gs-character-modeling/references/workflow.md) and [mascot examples](skills/gs-mascot-modeling/examples/).

### CPU quick start

Run the commands for your chosen skill from the repository root with Python 3.10+ in a virtual environment. Use a fresh output directory for each build.

```bash
# Humanoid: prepare design.json using the character workflow linked above.
python -m pip install numpy scipy pillow
python skills/gs-character-modeling/scripts/character_layers.py design.json work/human-01
python skills/gs-character-modeling/scripts/character_audit.py work/human-01
```

```bash
# Mascot: try the bundled pear design without preparing any artwork.
python -m pip install -r skills/gs-mascot-modeling/requirements.txt
python skills/gs-mascot-modeling/scripts/mascot.py build skills/gs-mascot-modeling/examples/pear.json work/pear-01
```

### When do I need a GPU?

| Task | Hardware and runtime |
| --- | --- |
| Character build and audit, mascot build and review | CPU only. These commands need no CUDA, IDOL, ComfyUI, or Spark setup. |
| Mascot skill's own sprite, map, and GIF export | CPU using NumPy, SciPy, Pillow, and OpenCV. |
| [Spark renderer](renderer/spark_demo/) for WebGL previews and sprite capture | Uses GPU acceleration by default. Set `SPARK_SOFTWARE=1` for software WebGL with SwiftShader. |
| [Local IDOL inference](docs/SETUP.md#4a-local-idol-sdk) with `gs-modeling-v3` | The documented setup uses CUDA-enabled PyTorch. |
| [Mesh extraction](skills/gs-to-mesh/SKILL.md) | CUDA acceleration is available for density extraction. |

These requirements cover the local tools. Running a vision model locally to interpret the artwork has separate hardware requirements.

[Try the interactive WebGL demo](https://fistacb.github.io/gs-modelflows/demo/) to inspect and animate a rigged model in your browser.

### Alternative: generate from a front image with IDOL

Choose `gs-modeling-v3` when you want the local IDOL SDK to infer the initial shape from a front RGBA image. Use `gs-rig-v3` to turn that run into a rigged `v1/` package for sprite or mesh export. This route does not require ComfyUI.

See **[v3 Local IDOL SDK Setup (`docs/SETUP.md#4a`)](docs/SETUP.md#4a-local-idol-sdk)** for the exact prerequisites.

```bash
# 1. Install package & verify readiness (confirm flow_readiness.gs-modeling-v3 / gs-rig-v3 are true)
pip install -e ".[all]"
python check_env.py

# 2. Front RGBA PNG -> static 3DGS PLY (local IDOL SDK, no ComfyUI required)
python skills/gs-modeling-v3/scripts/run.py front_rgba.png work/my-char/run01

# 3. Measured layered rigging -> downstream-compatible v1/ package
python skills/gs-rig-v3/scripts/run_rig.py work/my-char/run01 work/my-char/rig01 --plan work/my-char/rig_plan.json --auto-repair
```

<details>
<summary>Browse additional skills</summary>

1. **3DGS Modeling v3 (`gs-modeling-v3`)** — Fresh local `speridlabs/idol` 3DGS generation with automatic outer-outline softening, scale-free `auto_upright`, measured `side_image` thickness restoration with density-preserving Z-bridging, C² `face_dome` + `side_face_profile` alignment, and volume-preserving `head_neck_align`.
2. **3DGS Layered Rigging v3 (`gs-rig-v3`)** — Front-measured skeleton, 4-mode layered rigid/flexible cages (`draped` / `slung` / `rooted` / `cinched`), limb-barrier Harmonic DQS with auto-repair (leg-barrier guard & pose-island rebinding), 3-layer surface-sliding movable eyes/eyelids (RGB NCC alignment + 3D skin repainting) & dynamic surface mouth (`mouth_open`), `hide_parts` prop toggling, and full `v1/` package compatibility with all downstream skills.
3. **Static Props & Shared 3DGS Runtime (`gs-modeling`)** — Batch static prop/terrain generation (`mode: static_prop` → `v1_prop/`) plus shared headless `vork` / `ply_io` / `splat_ops` utilities imported by downstream skills. *(Legacy character flows `gs-modeling-v2` and `3dgs-hybrid-doll-pipeline` have been retired in favor of `gs-modeling-v3` + `gs-rig-v3`.)*
4. **2D / HD-2D Game Sprites & Artistic Themes (`gs-to-sprite`)** — Multi-angle transparent sprite sheets (`.png`), animated `.gif`, and pixel-aligned Depth/Normal maps via 1-pass `vork` Vulkan rendering (or dual-background matting), plus **8 built-in depth-aware artistic styles** (`--style paper_theater`, `papercut`, `sumie`, `shadow_puppet`, `stained_glass`, `watercolor`, `cyber_neon`, `paper_relief`).
5. **Watertight Mesh, 3D-Printable STL & Game-Ready 10k Rigged Low-Poly GLB (`gs-to-mesh`)** — **(a) 3D Printing**: high-resolution multi-view `vork` 16-bit depth TSDF Fusion or Gaussian density extraction, Exact Boolean miniature plinth attachment (`attach_miniature_base.py`), and 3-gate FDM printability QA (`check_print_mesh_qa.py`); **(b) 3D Games**: automated ~10,000-tri rigged low-poly `.glb` conversion (`build_game_lowpoly_glb.py`) with 2-pass 1024px Albedo + Normal baking and **mesh-surface Dijkstra geodesic skinning**.
6. **3D Volumetric Stage & Watercolor Compositing (`gs-stage`)** — Decoupled multi-layer 3D Frame, swappable Themes, standalone Splat props, true 3D A\* multi-story walkthroughs, and 2-pass depth-aware clear watercolor character/background separation (`watercolor_post.py`).
7. **Pose & Video Motion Transfer (`gs-pose-from-ref`)** — Transfer poses from a single reference image or full video (`pose_from_video.py`) onto any rigged `v1/` 3DGS character with optional `--to-sprite` HD-2D export.
8. **3DGS Relighting & World Lighting (`gs-relight`)** — Zero-retraining physics-inspired (`realistic`) and cel-soft (`anime`) 3DGS relighting (`relight_ply.py`) plus unified world-space 3D voxel sun-shadow raymarching, point lights, and animated wave-normal water reflections (`world_lighting.py`).
9. **3DGS Spatial VFX (`gs-vfx`)** — Loopable pure-Python 3DGS particle `.ply` sequences (`fireflies`, `embers`, `leaves`, `snow`, `rain`, `mist`) that composite in `vork` with 3D depth occlusion + optical bloom.
10. **Depth-Bokeh Thumbnails & Character Cards (`gs-poster`)** — Automatic 16:9 video thumbnails and 3:4 collector character cards using `vork` 16-bit depth-aware bokeh and genre-matched OFL typography (`Cinzel` + `Shippori Mincho`).
11. **Spatial Ambient & Footstep Audio (`gs-audio`)** — Pure-Python procedural + CC0 sample-hybrid 48 kHz stereo WAV generator (`wind`, `campfire`, `rain`, `river`, `cave_drone`, multi-surface walk trajectories with stereo panning & reverb).
12. **Camera-angle Pose Corrections (`gs-view-correct`)** — Add small, camera-yaw-dependent local joint offsets to the built-in `v1/` walk sprite export without changing the source rig or motion. See the [setup and example](skills/gs-view-correct/SKILL.md).

</details>

---

## Character and mascot examples

### Layered characters

**Fleur** shows how the outfit builds up around the body. **Rowan** shows the finished hood and cape from eight angles.

<img src="docs/assets/modeling/fleur-layers.png" width="680" alt="Fleur in five stages from the base to the finished outfit" />

<img src="docs/assets/modeling/rowan-views.png" width="680" alt="Eight views of Rowan showing the hood, cape and boots" />

### Mascots

The pink shark turnaround shows the fin and tail in profile. The three short loops below test movement at sprite size.

<img src="docs/assets/modeling/shark-views.png" width="576" alt="Pink shark from eight angles" />

| Pink shark | Rabbit | Pear |
| :---: | :---: | :---: |
| <img src="docs/assets/modeling/shark.gif" width="152" alt="Shark animation" /> | <img src="docs/assets/modeling/rabbit.gif" width="152" alt="Rabbit animation" /> | <img src="docs/assets/modeling/pear.gif" width="152" alt="Pear animation" /> |

### Motion and lighting tests

These clips add rigging, motion, and effects after modeling. The static builder produces the model only.

| Rowan · Hem contact | Sumi · Brush stroke |
| :---: | :---: |
| <img src="docs/assets/modeling/rowan-hem.gif" width="210" alt="Hem lifts as the leg moves" /> | <img src="docs/assets/modeling/sumi-fire.gif" width="298" alt="Sumi traces the kanji for fire with a large brush" /> |

- [Rowan in a gust](docs/assets/modeling/rowan-wind.png) — Compare the cape and skirt from three angles.
- [Lantern light](docs/assets/modeling/ninja-lantern.gif) (GIF, 6.61 s) — Moonlight, warm lanterns, and enemy glow on a moving ninja.
- [Shadow strike](docs/assets/modeling/ninja-shadow.gif) (GIF, 5.10 s) — A thrown needle breaks a lantern. The ninja crosses the darkened bridge and strikes from behind.

---

## Table of Contents

- [Character and mascot examples](#character-and-mascot-examples)
- [Choose a modeling skill](#choose-a-modeling-skill)
- [CPU quick start](#cpu-quick-start)
- [When do I need a GPU?](#when-do-i-need-a-gpu)
- [Showcase: Single 2D Image → Rigged 3DGS → 8-Direction HD-2D Sprites](#showcase-single-2d-image--rigged-3dgs--8-direction-hd-2d-sprites)
  - [Facial Expressions, Rigging & Motion QA (`gs-modeling`)](#facial-expressions-rigging--motion-qa-gs-modeling)
  - [8-Direction HD-2D Game Sprites & Animated GIFs (`gs-to-sprite`)](#8-direction-hd-2d-game-sprites--animated-gifs-gs-to-sprite)
  - [Real-Time 2D Lighting with Depth & Normal Maps (`--export-maps`)](#real-time-2d-lighting-with-depth--normal-maps---export-maps)
  - [Hero Posing & 3D-Printable Watertight Mesh (`gs-to-mesh`)](#hero-posing--3d-printable-watertight-mesh-gs-to-mesh)
  - [Game-Ready 10k Rigged Low-Poly GLB & Weapon Battle Animations (`gs-to-mesh`)](#game-ready-10k-rigged-low-poly-glb--weapon-battle-animations-gs-to-mesh)
  - [Batch Prop-Sheet → 32 Static 3DGS Assets (`gs-modeling`, `mode: static_prop`)](#batch-prop-sheet--32-static-3dgs-assets-gs-modeling-mode-static_prop)
  - [3D Volumetric Map Frame × Theme Swap × Real-Time 3D Lighting (`gs-stage`)](#3d-volumetric-map-frame--theme-swap--real-time-3d-lighting-gs-stage)
  - [Asset Showcase: 5-Cut Cinematic Short Movie (`gs-modeling` + `gs-stage`)](#asset-showcase-5-cut-cinematic-short-movie-gs-modeling--gs-stage)
  - [Video Motion Transfer → Rigged 3DGS & HD-2D Sprites (`gs-pose-from-ref`)](#video-motion-transfer--rigged-3dgs--hd-2d-sprites-gs-pose-from-ref)
  - [Anime Relighting, 3DGS Spatial VFX & Depth-Bokeh Posters (`gs-relight` + `gs-vfx` + `gs-poster`)](#anime-relighting-3dgs-spatial-vfx--depth-bokeh-posters-gs-relight--gs-vfx--gs-poster)
  - [8-Action Combat Sprites & 3-Hero HD-2D Party Battle](#8-action-combat-sprites--3-hero-hd-2d-party-battle-gs-modeling--gs-to-sprite--gs-stage)
  - [Artistic Sprite Styles, Paper Theater & 3D Shadow Boxes (`gs-to-sprite --style`)](#artistic-sprite-styles-paper-theater--3d-shadow-boxes-gs-to-sprite---style)
    - [How to Add Your Own Custom Game Theme (`sprite_styles.py`)](#how-to-add-your-own-custom-game-theme-sprite_stylespy)
  - [3DGS → Sprite Stacking & 2D→3D Portal Crossing (`build_sprite_stack.py`)](#3dgs--sprite-stacking--2d3d-portal-crossing-build_sprite_stackpy)
  - [Spatial Ambient & Footstep Audio (`gs-audio`)](#spatial-ambient--footstep-audio-gs-audio)
  - [Example Agent Prompts (How to Use)](#example-agent-prompts-how-to-use)
- [Architecture](#architecture)
- [Quick Start](#quick-start)
- [The Three Flows at a Glance](#the-three-flows-at-a-glance)
- [License](#license)

---

## Showcase: Single 2D Image → Rigged 3DGS → 8-Direction HD-2D Sprites

> The examples below use the legacy v1 workflow (`gs-modeling`). For new characters and mascots, [choose a modeling skill](#choose-a-modeling-skill).

Starting from **one front-facing 2D character image**, build a rigged 3DGS character and hand it off directly to `gs-to-sprite` to export consistent 8-direction HD-2D game sprites and animated GIFs.

| 1. Input (Single 2D Image) | 2. Rigged 3DGS (`gs-modeling`, 360° 8-View) |
| :---: | :---: |
| <img src="docs/assets/showcase/01_input_design.jpg" height="220" alt="Input 2D character design" /> | <img src="docs/assets/showcase/02_rigged_3dgs_turntable.jpg" height="220" alt="Rigged 3DGS 360 turnaround" /> |

### Facial Expressions, Rigging & Motion QA (`gs-modeling`)
Blink, wink, binocular gaze tracking, ±18° head turn, A-I-U-E-O lip-sync, arm raise/wave, and full-body walk/run/jump rendered in ~12 seconds on Spark GPU:

<p align="center">
  <img src="docs/assets/showcase/03_qa_motion_sheet.jpg" width="760" alt="12-panel facial expression and full-body motion QA sheet" />
</p>

### 8-Direction HD-2D Game Sprites & Animated GIFs (`gs-to-sprite`)
Exported directly from the rigged `anim.json` with black/white dual-pass exact alpha matting, warm tinted 1px pixel outlines, and unified flicker-free palettes (`80×80 px`, 48 colors, `pitch 14°` top-down telephoto camera):

| 8-Direction Circular Walk (HD-2D 80px, 3×) | HD-2D Diorama Preview (`--scene-preview`) |
| :---: | :---: |
| <img src="docs/assets/showcase/06_hd2d_circle_walk_8dir.gif" height="250" alt="8-direction HD-2D circular walk GIF" /> | <img src="docs/assets/showcase/05_hd2d_scene_preview_80px.gif" height="250" alt="HD-2D diorama scene preview GIF" /> |

<details>
<summary>View full 8-direction × 8-frame transparent sprite sheet (<code>spritesheet_80px.png</code>)</summary>
<p align="center">
  <img src="docs/assets/showcase/04_spritesheet_hd2d_8dir_80px.png" width="640" alt="8-direction x 8-frame HD-2D sprite sheet" />
</p>
</details>

### Real-Time 2D Lighting with Depth & Normal Maps (`--export-maps`)
Adding `--export-maps` exports pixel-aligned **camera-space depth** and **view-space normal** sprite sheets alongside the albedo sheet — enabling real-time 2D point lights, warm rim lighting, dynamic ground shadows, and 2.5D depth sorting with background props (all shaded purely from 2D sprites!):

<p align="center">
  <img src="docs/assets/showcase/09_maps_albedo_depth_normal.png" width="760" alt="Pixel-aligned Albedo, Depth, and View-Space Normal sprite maps" />
</p>

| Campfire Relighting (8-Dir Walk, Albedo+Depth+Normal) | Lantern Exploration with 3DGS Background Props |
| :---: | :---: |
| <img src="docs/assets/showcase/07_campfire_relight_8dir.gif" height="230" alt="Nighttime campfire 8-direction relighting GIF" /> | <img src="docs/assets/showcase/08_chest_explore_relight.gif" height="230" alt="Lantern exploration around treasure chest with 3DGS props GIF" /> |

### Hero Posing & 3D-Printable Watertight Mesh (`gs-to-mesh`)
Using the same Harmonic DQS skeleton, you can pose the character with custom 3DGS props (e.g., raised vintage lantern, curious head tilt, widened natural figure stance with boots grounded at `Z = 0`) and export a **single-component, watertight, FDM-ready `.stl` / `.glb`** via anisotropic Gaussian density extraction, concave-safe solid filling, edge-preserving **bilateral normal denoising**, and automatic BVHTree wall-thickness audit:

<p align="center">
  <img src="docs/assets/showcase/10_posed_lantern_3dgs.jpg" width="760" alt="Posed 3DGS character holding a lantern (4-view preview)" />
</p>

<p align="center">
  <img src="docs/assets/showcase/11_watertight_stl_clay_8view.jpg" width="760" alt="Watertight 32mm miniature STL 8-view clay QA with bilateral normal denoising" />
</p>

- **Verified Print Output (`hood01_lantern_32mm_fdm.stl`)**: `nonmanifold_edges = 0` · `components = 1` · `min_z = 0.0 mm` · `32.0 × 31.9 × 44.2 mm` · FDM `0.4 mm` nozzle audit (`p05 = 0.45 mm`, `median = 1.47 mm`, `< 1 nozzle = 2.8%`).

### Game-Ready 10k Rigged Low-Poly GLB & Weapon Battle Animations (`gs-to-mesh`)
While **3D printing** benefits from high-resolution TSDF meshes (since slicers ignore normal maps), **real-time 3D games** (Unity, Godot, Unreal, Three.js) need lightweight rigged `.glb` meshes with baked PBR textures. `build_game_lowpoly_glb.py` converts a rigged `v1/` 3DGS character into a **~10,000-triangle rigged `.glb` (~2.6–3.5 MB)** in one command (verified on the 3 characters below):
- **2-Pass Texture Bake (1024px)**: Self-bakes vertex colors into the UV atlas first, then overlays high-to-low Albedo & tangent-space Normal baking (`use_clear=False`) to suppress ray-miss holes on thin hair strands and ribbon edges (verified on 3 showcase models).
- **Mesh-Surface Geodesic Skinning (21–22 Bones)**: Computes vertex-to-bone weights via **Dijkstra shortest paths along the mesh surface** instead of Euclidean distance, reducing arm-to-skirt and cape bleed during overhead weapon swings.
- **Centered Limb Pivots**: `clamp_shoulder_half_width` and `snap_leg_joint_y_center` keep shoulder/hip/knee/ankle joints centered inside the mesh volume, verified with an automatic `skeleton_audit_front_side.png` overlay.

Below, the exact same 3DGS heroines (`rose-knight-01`, `sakura-archer-01`, `snowdrop-02`) are shown side-by-side comparing their **HD-2D battle sprites** (`gs-to-sprite`) against their **10k rigged low-poly 3D `.glb` models** (`gs-to-mesh`) performing synchronized weapon battle motions:

<p align="center">
  <img src="docs/assets/showcase/29_rose_lowpoly_weapon_battle.gif" width="720" alt="Rose Knight: HD-2D Sprite vs 10k Rigged Low-Poly 3D Sword Slash" />
</p>
<p align="center">
  <img src="docs/assets/showcase/30_sakura_lowpoly_weapon_battle.gif" width="720" alt="Sakura Archer: HD-2D Sprite vs 10k Rigged Low-Poly 3D Recurve Bow Shot" />
</p>
<p align="center">
  <img src="docs/assets/showcase/31_snowdrop_lowpoly_weapon_battle.gif" width="720" alt="Snowdrop: HD-2D Sprite vs 10k Rigged Low-Poly 3D Frost Staff Beam" />
</p>

<details>
<summary>View 3-character 10k Low-Poly weapon battle keyframe QA sheet & CLI usage</summary>
<p align="center">
  <img src="docs/assets/showcase/32_trio_lowpoly_weapon_qa.jpg" width="760" alt="Rose Knight, Sakura Archer, and Snowdrop 10k Low-Poly weapon battle keyframes" />
</p>

```bash
# Convert any rigged v1/ 3DGS character into a ~10,000-tri rigged game-ready .glb
python skills/gs-to-mesh/scripts/build_game_lowpoly_glb.py \
  --char-v1 path/to/v1 \
  --out-dir work/my-char/lowpoly_10k \
  --target-tris 10000 --tex-size 1024 --grid-res 280
```
</details>

### Batch Prop-Sheet → 32 Static 3DGS Assets (`gs-modeling`, `mode: static_prop`)
Given a single multi-object prop sheet (black, white, or transparent background), `batch_static_props.py` auto-segments every non-overlapping prop with neighbor-free masks, runs resumable ComfyUI / TripoSplat batch generation (with proactive process recycling for 8 GB GPUs), converts each to upright Blender Z-up with real-world height scaling, `Z = 0` bottom-center pivot, and `meta.json` (`v1_prop/`), and renders an upright 3DGS contact sheet:

<p align="center">
  <img src="docs/assets/showcase/12_forest_pack_32_3dgs.jpg" width="760" alt="32 forest village 3DGS static props batch-generated from a single 2D prop sheet" />
</p>

### 3D Volumetric Map Frame × Theme Swap × Real-Time 3D Lighting (`gs-stage`)
Separating **Frame** (multi-layer 3D walkable spans, stairs, overpasses, prop anchors, lights), **Theme** (image-compiled palettes, swappable `irregular_ruin` / `crisp_brick` / `ashlar_cut` masonry, `moss_amount`, `floor_wall_contrast`), and **standalone Splat objects** (`v1_prop/` + rigged `v1/`), `gs-stage` compiles true multi-layer 3D navigation (`(ix, iy, span_idx)` with step-height & headroom limits) and applies real-time Position+Normal **3D Directional Sun Shadow Maps** (morning vs golden-hour sunset elevation, dynamic character cast shadow, bridge underpass darkening) and **Night Relighting** (slab-occluded handheld lantern + drifting 3D firefly micro-lights with depth occlusion):

> **[▶ Launch Live Interactive WebGL2 Demo (PC & Mobile)](https://fistacb.github.io/gs-modelflows/demo/)** — Walk `hood-01` across the 2-story 3D stage (`WASD` / Tap / Touch Joystick), press `T` to swap **Forest ↔ Desert** live, and drag the **Time of Day** slider to sweep real-time 3D sun shadows and night fireflies!

<p align="center">
  <img src="docs/assets/showcase/14_stage_3d_crossing_walk.gif" width="760" alt="2x2 same-frame 3DGS walkthrough: Forest Morning Sun & Night Fireflies vs Desert Evening Sunset & Night Fireflies" />
</p>

<details>
<summary>View same-frame Forest Ruins (<code>irregular_ruin</code>) vs Desert Ruins (<code>crisp_brick</code>) theme swap comparison</summary>
<p align="center">
  <img src="docs/assets/showcase/13_stage_ruins_4view.jpg" width="760" alt="Same 2-story 3D frame rendered with Forest Ruins vs Desert Ruins theme JSON" />
</p>
</details>

### Asset Showcase: 5-Cut Cinematic Short Movie (`gs-modeling` + `gs-stage`)
Combining assets built across the pipeline — rigged `hood-01` (with eye blink, gaze, and Harmonic DQS posing), antique brass cage `cage-01` (`v1_prop/`) with a procedural luminous white butterfly fluttering inside, and the 2-story mossy forest ruins (`gs-stage`) with 1.5× SSAA (`1920×1080 → 720p`), screen-space butterfly relighting, warm distant arch light, and 12 drifting 3D fireflies — produces a 16.5-second 5-cut short film purely from local 3DGS assets:

> **[▶ Watch Full 720p 24fps HD Short Movie (Browser Player)](https://fistacb.github.io/gs-modelflows/demo/movie.html)**

<p align="center">
  <a href="https://fistacb.github.io/gs-modelflows/demo/movie.html">
    <img src="docs/assets/showcase/15_short_movie_midnight_arch.gif" width="680" alt="5-cut 3DGS short movie preview: hood-01 holding a glowing white butterfly lantern approaching a moonlit mossy stone arch" />
  </a>
</p>

<details>
<summary>View 5-cut HD storyboard digest (<code>15_short_movie_midnight_arch_5cuts.jpg</code>)</summary>
<p align="center">
  <img src="docs/assets/showcase/15_short_movie_midnight_arch_5cuts.jpg" width="760" alt="5-cut HD storyboard digest of Beyond the Midnight Arch" />
</p>
</details>

### Video Motion Transfer → Rigged 3DGS & HD-2D Sprites (`gs-pose-from-ref`)
Extract 17 COCO keypoints from any reference photo or video, lift 2D limbs to twist-free 3D FK rotations with Bilateral color-aware Harmonic DQS skinning (`cape_core` & skirt-safe weights), and render both 3DGS motion sequences and game-ready transparent HD-2D sprites (`--to-sprite`) in a single `vork` batch:

| Reference Video → Rigged `hood-01` 3DGS (`pose_from_video.py`) | Auto-Exported 128px HD-2D Motion Sprite (`--to-sprite`) |
| :---: | :---: |
| <img src="docs/assets/showcase/16_pose_from_video_hood01.gif" height="240" alt="Reference video motion transferred to rigged hood-01 3DGS" /> | <img src="docs/assets/showcase/17_pose_to_sprite_hood01_128px.gif" height="240" alt="128px transparent HD-2D animated sprite exported directly from video motion" /> |

### Anime Relighting, 3DGS Spatial VFX & Depth-Bokeh Posters (`gs-relight` + `gs-vfx` + `gs-poster`)
Relight any 3DGS `.ply` without retraining (`sunset` anime cel-soft shading), composite loopable 3DGS falling leaves & fireflies (`gs-vfx`) with true 3D depth occlusion + optical bloom, and auto-generate 16:9 video thumbnails and 3:4 character reveal cards using `vork` 16-bit depth-aware bokeh and bundled OFL fantasy typography (`Cinzel` + `Shippori Mincho`):

| Sunset Anime Relight + 3DGS Leaves/Fireflies (`gs-relight` + `gs-vfx`) | 3:4 Character Reveal Card (`gs-poster --layout card`) |
| :---: | :---: |
| <img src="docs/assets/showcase/20_hood01_relight_vfx.gif" height="320" alt="hood-01 sunset anime relight with 3DGS falling leaves and fireflies VFX" /> | <img src="docs/assets/showcase/19_hood01_poster_card.jpg" height="320" alt="hood-01 3:4 fantasy character reveal card with depth bokeh" /> |

<p align="center">
  <img src="docs/assets/showcase/18_hood01_poster_thumbnail.jpg" width="760" alt="hood-01 16:9 depth-bokeh video thumbnail with Shippori Mincho and Cinzel typography" />
</p>

### 8-Action Combat Sprites & 3-Hero HD-2D Party Battle (`gs-modeling` + `gs-to-sprite` + `gs-stage`)
Driving multiple rigged `v1/` characters (`rose-knight-01`, `sakura-archer-01`, `snowdrop-02`) with custom 3DGS weapon/VFX props (thorn sword, rose petals, magic blasts) against a 3DGS boss (`fox-wing-01`) over a 3DGS ruins stage produces consistent 8-action combat sprite sheets and full HD-2D RPG battle scenes purely from local 3DGS assets:

| 8-Action Combat Set (3DGS Sword & Rose VFX) | 100% 3DGS 3-Hero HD-2D Party Battle |
| :---: | :---: |
| <img src="docs/assets/showcase/22_action_showcase_8actions.gif" height="250" alt="8-action HD-2D combat sprite showcase GIF with 3DGS sword and rose VFX" /> | <img src="docs/assets/showcase/21_party_battle_hd2d.gif" height="250" alt="3-hero HD-2D party battle scene built entirely from 3DGS assets" /> |

### Artistic Sprite Styles, Paper Theater & 3D Shadow Boxes (`gs-to-sprite --style`)
Because `vork` renders a pixel-aligned **16-bit depth map** alongside every RGBA sprite frame, `gs-to-sprite` can restyle the exact same 3DGS characters, motions, and props into completely different game genres via `--style` — with **zero retraining**:

<p align="center">
  <img src="docs/assets/showcase/23_sprite_styles_6themes.png" width="760" alt="6 artistic sprite styles generated from the same 3DGS render: papercut, shadow puppet, sumi-e, stained glass, watercolor, cyber neon" />
</p>

| Paper Theater Diorama (`paper_theater` + `papercut`) | Sumi-e Emaki Scroll (`sumie`) |
| :---: | :---: |
| <img src="docs/assets/showcase/24_diorama_paper_theater_clean.gif" height="225" alt="Paper Theater parallax diorama GIF with depth-controlled cardstock edges" /> | <img src="docs/assets/showcase/25_diorama_sumie_scroll.gif" height="225" alt="Sumi-e ink-wash emaki scroll diorama GIF" /> |

By pairing **`paper_theater`** (part-based 5-layer cardstock with extruded cream cross-sections and foam-spacer drop shadows — small facial features are automatically absorbed into parent parts so eyes never protrude) on the hero & foreground with soft **`papercut`** on recessed midground 3DGS props, you can assemble museum-grade **7-layer 3D Shadow Box** scenes for any character and theme color:

<p align="center">
  <img src="docs/assets/showcase/26_shadowbox_4chars_gallery.jpg" width="760" alt="4 posed characters in themed 7-layer 3D Shadow Boxes: Rose Knight, Sakura Archer, Snowdrop, and Detective" />
</p>

| 4-Character Parallax Shadow Box Reel | Rose Knight Sword-Slash Shadow Box |
| :---: | :---: |
| <img src="docs/assets/showcase/27_shadowbox_4chars_reel.gif" height="260" alt="4 posed characters animated parallax shadow box reel GIF" /> | <img src="docs/assets/showcase/28_shadowbox_rose_slash.gif" height="260" alt="Rose Knight 7-layer animated sword slash shadow box GIF" /> |

#### How to Add Your Own Custom Game Theme (`sprite_styles.py`)
Every artistic shader lives in a single self-contained module: `skills/gs-to-sprite/scripts/sprite_styles.py`. You can add a custom style for your game (e.g., woodblock print, claymation, oil paint, Game Boy 4-tone) in 3 steps:

1. **Write a style function** in `skills/gs-to-sprite/scripts/sprite_styles.py` that receives `(rgb: float32[H,W,3], alpha: float32[H,W], depth: float32[H,W] | None, seed: int)` and returns an `RGBA` `PIL.Image`:
   ```python
   def style_my_woodblock(rgb, alpha, depth=None, seed=0):
       # rgb: 0..255 float32, alpha: 0..1 float32, depth: 0..1 (1 = nearest)
       ...
       return Image.fromarray(out_rgba, mode="RGBA")
   ```
2. **Register the style name** in `AVAILABLE_STYLES` and dispatch it inside `apply_sprite_style()` in the same file.
3. **Run across any character or prop** immediately — `render_hd2d_sprites.py` automatically enables 16-bit `vork` depth whenever `--style != hd2d`:
   ```bash
   python skills/gs-to-sprite/scripts/render_hd2d_sprites.py \
     --char-v1 path/to/v1 --out-dir work/my-char/woodblock \
     --backend vork --style my_woodblock --size 256 --render-res 512
   ```

### 3DGS → Sprite Stacking & 2D→3D Portal Crossing (`build_sprite_stack.py`)
`skills/gs-to-sprite/scripts/build_sprite_stack.py` automatically slices any 3DGS `.ply` horizontally along Z into **Sprite Stacking** slice sheets (`--mode pixel` 48px for ultra-lightweight Vanilla JS / 2D engines, `--mode anime` 144px cel-shaded smooth stacks, or `--mode ultrahd` 256px / ~230 layers) — unlocking topology-free **360° magical morphs**, **clean sword slice-cuts**, **teleport build-ups**, and offline HTML5 Canvas viewers (`--export-html`):

| 144px Anime 360° Stack Morph (`--effect morph`) | Hybrid 10k 3D Sword Slash × Sprite-Stack Slice-Cut |
| :---: | :---: |
| <img src="docs/assets/showcase/34_anime_stack_morph.gif" height="240" alt="144px smooth anime Sprite Stacking 360-degree magical transformation: Rose Knight to Sakura Archer to Snowdrop" /> | <img src="docs/assets/showcase/35_rose_slash_mushroom_cut.gif" height="240" alt="10k 3D Rose Knight sword slash cutting a 144px anime Sprite-Stacked Red Mushroom cleanly in half" /> |

Because the same character exists cleanly as both a 2D pixel sprite and a 10k rigged 3D `.glb`, you can even stage **seamless 2D Pixel World → 3D World dimensional portal crossings** with a sweeping wide-angle 3D camera orbit reveal:

<p align="center">
  <img src="docs/assets/showcase/33_portal_2d_to_3d_orbit.gif" width="680" alt="Rose Knight walking through a dimensional portal from a flat 2D pixel world into a sweeping 27mm 3D valley" />
</p>

<details>
<summary>CLI example: 3DGS → Sprite Stacking slice sheet + effect GIF + HTML5 viewer</summary>

```bash
# 48px retro pixel stack + slice-cut GIF + offline HTML5 viewer (zero WebGL!)
python skills/gs-to-sprite/scripts/build_sprite_stack.py \
  --ply path/to/v1_prop/prop.ply \
  --out-dir work/my-prop/stack_pixel \
  --mode pixel --effect slice_cut --export-html

# 144px anime cel-shaded stack + 360° morph into a second character
python skills/gs-to-sprite/scripts/build_sprite_stack.py \
  --ply path/to/rose/v1/master.ply \
  --morph-ply path/to/sakura/v1/master.ply \
  --out-dir work/rose/stack_morph \
  --mode anime --effect morph --frames 36
```
</details>

### Spatial Ambient & Footstep Audio (`gs-audio`)
Generate broadcast-clean 48 kHz stereo WAV tracks directly from a scene JSON spec (`wind`, `campfire`, `rain`, `river`, `cave_drone`, `room_tone` + multi-surface `stone`/`wood`/`gravel`/`grass`/`water` walk trajectories with equal-power stereo panning, distance attenuation, and outdoor/cave reverb — plus optional CC0 one-shot sample overrides).

### Example Agent Prompts (How to Use)
Once installed in **Antigravity**, **Claude Code**, or **Codex**, just attach a 2D character image and ask naturally:

- **Build a rigged 3DGS character (current v3: `gs-modeling-v3` → `gs-rig-v3`)**:
  > *"From this front image (and side view), generate and refine a static 3DGS with `gs-modeling-v3`, then rig it with `gs-rig-v3` (layered cages, movable eyes/mouth, `v1/` package, and QA video)."*
- **Export HD-2D walking sprites (`gs-to-sprite`)**:
  > *"Using `gs-to-sprite`, generate an 8-direction 80px HD-2D walking sprite sheet (48 colors, `pitch 14°`) with `--scene-preview` and an animated GIF."*
- **Pose and export a 3D-printable STL (`gs-to-mesh`)**:
  > *"Pose the character holding a lantern in a natural figure stance, then convert it with `gs-to-mesh` into a watertight 32mm-base STL (`--opening 1 --fdm-nozzle-mm 0.4`) with 8-view clay QA."*
- **Convert a rigged 3DGS character to a game-ready 10k low-poly GLB (`gs-to-mesh`)**:
  > *"Convert this rigged `v1/` character into a 10,000-tri game-ready rigged `.glb` using `build_game_lowpoly_glb.py` (2-pass 1024px Albedo + Normal bake and geodesic skinning) and render a motion test GIF."*
- **Customize sprite style on the fly**:
  - Retro RPG: `--size 64 --colors 32 --num-frames 4`
  - Classic HD-2D: `--size 80 --colors 48 --pitch 14 --fov 11 --scene-preview`
  - High-res ARPG / Action: `--size 160 --colors 128 --pitch 0 --no-outline`
- **Future motion retargeting**: Because the pipeline cleanly separates `v1/rig_skeleton.json` → `anim.json` → `gs-to-sprite`, external motion generators (such as Kimodo or BVH/SMPL retargeting) can drive the rig to batch-produce 8-direction attack, spellcast, idle, or dance sprites while preserving character identity.

---

## Architecture

```text
gs-modelflows/
├── AGENTS.md                   # Codex / generic agent instructions
├── CLAUDE.md                   # Claude Code instructions
├── install_skills.py           # Sync repo skill dirs & install globally for Antigravity / Claude / Codex
├── shared/                     # Core Python modules (PLY I/O, Harmonic DQS, procedural mouth, config)
├── renderer/spark_demo/        # Headless three.js + Spark GPU SplatSkinning renderer
├── skills/                     # Canonical skill sources (Single Source of Truth)
│   ├── gs-character-modeling/  # Recommended for layered humanoids (CPU)
│   ├── gs-mascot-modeling/     # Recommended for mascots (CPU)
│   ├── gs-modeling-v3/         # Front (+Side) -> Local IDOL -> Measured Static 3DGS PLY
│   ├── gs-rig-v3/              # IDOL run -> 4-Mode Cages + Surface Eyes/Mouth -> v1/
│   ├── gs-modeling/            # Static Props (v1_prop/) & shared utilities (vork_render.py / ply_io.py)
│   ├── gs-stage/               # Multi-layer 3D Stage Frame x Theme x 3D Walkthrough x Watercolor Post
│   ├── gs-to-sprite/           # 3DGS -> 2D / HD-2D Sprites, GIFs & Depth/Normal Maps
│   ├── gs-to-mesh/             # 3DGS -> High-Res vork TSDF / Density Mesh -> STL / 10k GLB + Print QA
│   ├── gs-relight/             # Zero-retraining Relighting & 3D Voxel Sun/Water Lighting (world_lighting.py)
│   ├── gs-pose-from-ref/       # Single-Image & Video Motion Transfer onto Rigged v1/
│   ├── gs-vfx/                 # Procedural 3DGS Spatial Particle & Weather VFX (.ply sequences)
│   ├── gs-poster/              # 16-bit Depth-Bokeh 16:9 Thumbnails & 3:4 Character Cards
│   ├── gs-audio/               # Procedural + Sample-Hybrid Spatial Ambient & Footstep WAVs
│   └── gs-view-correct/        # Camera-yaw-dependent local joint pose corrections
├── .agents/skills/             # Auto-discovered by Codex / Agent Skills hosts
├── .claude/skills/             # Auto-discovered by Claude Code
└── .agent/skills/              # Auto-discovered by Antigravity
```

---

## Quick Start

### 1. Python and renderer setup for IDOL and Spark

For the two recommended modeling skills, use the [CPU quick start](#cpu-quick-start).

See [docs/SETUP.md](docs/SETUP.md) for the complete step-by-step setup (**v3 Local IDOL SDK setup: [Section 4a](docs/SETUP.md#4a-local-idol-sdk)**; optional legacy ComfyUI setup: [Section 4b](docs/SETUP.md#4b-local-comfyui-optional-legacy-v1--static-props--triposplat)).

```bash
pip install -e ".[all]"
cd renderer/spark_demo && npm install && npm run sync-vendor
cd ../..
python check_env.py
```

Optional environment variables (defaults auto-detect when available):

| Variable | Purpose | Default |
| :--- | :--- | :--- |
| `GS_IDOL_PYTHON` | IDOL only. Path to Python executable with `speridlabs/idol-sdk` installed | current Python |
| `HF_HOME` | Hugging Face model cache directory (set `HF_HUB_OFFLINE=1` for offline cached runs) | Hugging Face default |
| `GS_COMFYUI_DIR` | Local ComfyUI repository root (legacy v1 / `_splat_density` acceleration) | *(unset — uses PyTorch fallback)* |
| `GS_COMFYUI_URL` | Local ComfyUI API endpoint (legacy v1) | `http://127.0.0.1:8188` |
| `GS_BLENDER_BIN` | Path to Blender CLI executable (`>= 4.2` / `5.x`) | `blender` |
| `GS_SPARK_DIR` | Path to `renderer/spark_demo` (recommended when using global skills) | auto-detected |
| `SPARK_CHROME` | Path to Chrome/Chromium executable for headless WebGL | auto-detected |
| `SPARK_SOFTWARE` | Set to `1` to force SwiftShader software WebGL | `0` |

> **Platform & Language Notes**:
> - Verified primarily on **Windows 11 (NVIDIA GPU)**; macOS and Linux are supported via cross-platform WebGL flags (`SPARK_SOFTWARE=1` fallback available).
> - Top-level docs (`README.md`, `AGENTS.md`, `docs/SETUP.md`) are in English; detailed `SKILL.md` workflow guides are currently written in Japanese (readable by all supported coding agents).

### 2. Using with Antigravity, Claude Code, or Codex

- **Project-local (zero setup)**: Just `git clone` and open `gs-modelflows` in Antigravity, Claude Code, or Codex — the `.agent/skills/`, `.claude/skills/`, and `.agents/skills/` directories are discovered automatically.
- **Global install (use from any workspace)**:

```bash
# Install all registered skills for all supported agents
python install_skills.py --target all

# Install a single skill with its shared Python modules
python install_skills.py --target codex --only gs-character-modeling
python install_skills.py --target claude --only gs-mascot-modeling

# Or target a specific agent
python install_skills.py --target claude
python install_skills.py --target codex
python install_skills.py --target antigravity
```

---

## The Three Flows at a Glance

These examples cover the IDOL pipeline and downstream exports. For measured character and mascot builds, see [Choose a modeling skill](#choose-a-modeling-skill).

### Flow 1: `gs-modeling-v3` → `gs-rig-v3` (Front Image → Static PLY → Rigged `v1/`)
```bash
# 1. Generate static 3DGS via local IDOL SDK (auto outline softening + fixed-camera QA)
python skills/gs-modeling-v3/scripts/run.py front_rgba.png work/my-char/run01

# 2. (Optional) Apply measured side-view thickness, face profile, and head-neck alignment
python skills/gs-modeling-v3/scripts/run.py work/my-char/run01 work/my-char/pass01 --refine --config measures.json

# 3. Build 4-mode layered cages + 3-layer movable eyes/mouth -> downstream-compatible v1/
python skills/gs-rig-v3/scripts/run_rig.py work/my-char/pass01 work/my-char/rig01 --plan rig_plan.json --auto-repair
```

### Flow 2: `gs-to-sprite` (`v1/` → 2D / HD-2D Sprites & GIFs)
```bash
python skills/gs-to-sprite/scripts/render_hd2d_sprites.py \
  --anim-json path/to/anim.json \
  --out-dir work/my-char/sprites \
  --size 160 \
  --directions front:0,diag:40,side:90,back:180 \
  --scene-preview
```
- Supports arbitrary sprite resolutions (`64`, `80`, `128`, `160`, `224`, etc.)
- Dual-background (`#000000` / `#ffffff`) difference matting suppresses 3DGS edge fringe cleanly
- Unified palette quantization with highlight preservation reduces frame-to-frame flicker

### Flow 3: `gs-to-mesh` (3DGS → Density Mesh → Watertight STL / GLB)
```bash
# 1. Extract watertight surface mesh from 3DGS Gaussian density field
python skills/gs-to-mesh/scripts/extract_density_mesh.py \
  --ply work/my-char/posed.ply \
  --out work/my-char/body_mesh.npz \
  --threshold 0.33 --closing 2 --grid-res 380

# 2. Voxel union + optional miniature base + manifold check + STL/GLB export + 6-view QA
blender -b --python skills/gs-to-mesh/scripts/assemble_watertight_stl.py -- \
  --body-npz work/my-char/body_mesh.npz \
  --out-stl work/my-char/model_25p4mm.stl \
  --add-base --base-diameter-mm 25.4 \
  --render-qa-dir work/my-char/qa_mesh
```

---

## License

MIT License — see [LICENSE](LICENSE).

> **Third-party models & tools**: External models and tools referenced by optional workflows (such as Idol, FLUX.2-dev, DINOv3, TripoSplat, BiRefNet, ComfyUI, Blender, three.js, and `@sparkjsdev/spark`) are **not** bundled in this repository and remain subject to their respective licenses.
