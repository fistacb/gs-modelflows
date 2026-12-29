# gs-modelflows Agent Instructions

This repository provides modular **3D Gaussian Splatting (3DGS)** production skills and shared CLI tools that work across **Antigravity**, **Claude Code**, and **OpenAI Codex**.

## Available Skills (`skills/`)

1. CPU modeling: use `skills/gs-character-modeling/SKILL.md` for humans, `skills/gs-mascot-modeling/SKILL.md` for mascots and `skills/gs-prop-modeling/SKILL.md` for static props. Use `gs-character-rig` for humanoid rigging and secondary motion, and `gs-stage` for placement. Archived workflows under `old/` are opt-in only.
2. **`gs-to-sprite`** (`skills/gs-to-sprite/SKILL.md`)
   - Converts rigged or static 3DGS models into game-ready 2D / HD-2D sprite sheets (`.png`), transparent animated GIFs, and optional diorama previews using Spark GPU dual-background difference matting, telephoto/orthographic-like cameras, tinted 1px pixel outlines, and unified palettes.
3. **`gs-to-mesh`** (`skills/gs-to-mesh/SKILL.md`)
   - Converts 3DGS `.ply` models into watertight meshes and 3D-printable unified `.stl` / `.glb` files via 3D Gaussian density evaluation, morphological volume filling, marching cubes, Blender voxel remesh union, optional miniature circular base, and 6-view clay QA comparison.

4. **`gs-view-correct`** (`skills/gs-view-correct/SKILL.md`)
   - Applies camera-yaw keyed local joint corrections to the `v1/` walk sprite exporter with `--view-correct-profile`.

## Repository Layout

- `shared/` — Agent-agnostic core Python modules (`ply_io.py`, `harmonic_dqs.py`, `procedural_mouth.py`, `config_loader.py`).
- `renderer/spark_demo/` — Headless Chrome + three.js + Spark GPU renderer (`capture.mjs`, `capture.js`, `capture.html`).
- `skills/` — Canonical skill definitions (Single Source of Truth).
- `.agents/skills/`, `.claude/skills/`, `.agent/skills/` — Auto-discovered copies kept in sync via `python install_skills.py --sync-repo`.

## Environment Variables (No Hardcoded Paths)

- `GS_COMFYUI_DIR` — Path to local ComfyUI installation (optional; accelerates `_splat_density`).
- `GS_COMFYUI_URL` — Local ComfyUI endpoint (default: `http://127.0.0.1:8188`).
- `GS_BLENDER_BIN` — Path to Blender CLI executable (default: `blender` on `PATH`).
- `GS_SPARK_DIR` — Path to `renderer/spark_demo` (recommended when skills are installed globally).
- `SPARK_CHROME` — Path to Chrome/Chromium binary for `renderer/spark_demo/capture.mjs` (auto-detected if omitted).
- `SPARK_SOFTWARE=1` — Force SwiftShader software WebGL fallback when no GPU is available.

Run `python check_env.py` first to inspect environment readiness. See `docs/SETUP.md` for full installation steps.

## Working Rules

- Never hardcode user-specific absolute paths or character-specific constants into scripts.
- Keep all generated `.ply`, `.stl`, `.blend`, `.png`, `.gif`, `.mp4`, and temporary frames inside a gitignored `work/<character>/` directory.
- When editing any file under `skills/`, run `python install_skills.py --sync-repo` to keep `.agents/skills/`, `.claude/skills/`, and `.agent/skills/` synchronized.

## gs-character-layers のルール

利用と改修では、次のルールを守る。

### 利用するとき

- 新しい `work/<character>/` に原画だけを置いて始める。以前の測定、素体、設定、生成物は使わない。
- 計測 → 論理配置 → 生成 の順に進める。
- 原画に見えている部分の数値は、必ず原画から測る。推論で決めない。
- 推論は、パーツの特定、配置の決定、見えない部分の補完に使う。
- 服や髪に隠れた素体など、見えない部分は推論と推定で作る。推定は、その原画の関節、見えている肌、服の輪郭、人体の構造をもとに、原画ごとに行う。
- 図どうしが合わないときは正面図を優先し、厚みは側面図から取る。
- 図だけで決まらない所は、解剖学とイラストレーションの知識で補完する。
- 描かれているパーツはすべて作る。省く必要があるときは、先にユーザーに確認する。
- 生成したモデルを個別に直さない。
- 合否は、生成結果の画像を原画と比べて決める。

### 改修するとき

- 計測、論理配置、生成の処理を混ぜない。生成の処理で測定や配置の判断をしない。
- 点は図に合わせて立体に配置する。配置した点を削る処理を入れない。
- 特定のデザインの情報、キャラクター専用の処理を入れない。
- 見えない部分を推定する処理は残す。推定した結果の値を固定して、どの原画にも一律に当てはめない。
- 計測できるものは、ローカルモデルかスクリプトで処理し、エージェントの判断に頼らない。CPU で動くものを優先する。
- 不合格の原因がどの工程にあるかを特定し、計画を立ててから直す。
- 改修が終わってから生成する。確認は、新しい `work/<character>/` で計測からやり直す。
- コードを変えたら、`SKILL.md` と `references/` の手順も同じ内容に直す。
