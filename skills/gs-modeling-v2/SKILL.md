---
name: gs-modeling-v2
description: >-
  Next-generation procedural-first 3D Gaussian Splatting (3DGS) character & static-prop pipeline
  (experimental replacement for gs-modeling). Eliminates legacy scripts/hardcodes: auto-derives
  proportions and character-specific Lab skin models from 01_input/landmarks.json + front_rgba.png,
  applies edge de-fringing and v2 Idol-safe normalization (oversize + disconnected floater pruning),
  and enforces landmark-anchored symmetric eye/face fitting across Stages 1-5 (`v1/` + `v1_prop/`).
  Use when testing or building 3DGS characters/props with the cleaner v2 procedural pipeline.
---

# 3DGS Procedural Modeling & Rig Pipeline v2（5 段階）

> [!NOTE]
> `gs-modeling-v2` は既存の `gs-modeling` を置き換える前提で設計した**クリーン版（旧手順・旧スクリプト・固定値ヒューリスティック排除）**です。検証で精度と安定性が確認できたら `gs-modeling` へ昇格します。

## スキルの目的
1. **プロシージャル優先の安定した初回モデル構築**: 原画（`01_input/front_rgba.png`）と `01_input/landmarks.json` から比率・目元ジオメトリ・キャラ固有の肌色モデル（CIE Lab）を自動算出し、手書き固定値や色クラスタ頼みのブレをなくす。
2. **クリーンな 3DGS（`.ply`）＋可動顔＋リグ付き `v1/` パッケージ**: デザイン画に準拠した造形・スタイル可変の動的アイ（瞬き・ウインク・視線）・動的口（あいうえお）・調和 DQS リグを 1 本道で構築する。

---

## 核心ルール
1. **Python（NumPy/SciPy）処理 ＋ `vork` / SparkJS レンダリング**: 座標変換・クリーン・フィッティング・スキンは Python で完結させ、静止画確認は `vork`（`render_views.py`）、動画・GPU スキンは SparkJS を使う。
2. **データ駆動（固定値禁止）**: 顔の比率・目のサイズ・肌色閾値・ボーン位置をキャラ固定値で直書きしない。必ず Stage 1 の `derive_config_from_landmarks.py` で `landmarks.json` と `front_rgba.png` から自動算出する。
3. **SSoT フォルダ規約の徹底**: 各段階は前段階の確定ファイルのみを読む（旧 `input/front_refined.png` や旧 `outputs/step1_normalized.ply` 等の二重パスは廃止）。
4. **形の破綻を上流で直す → 色・陰影**: 原画にないゴミ・突起・穴・過大スプラット・歪みは上流の形から直す。色で隠さない。
5. **UTF-8（BOM なし）・ディスク空き 10 GB 以上**: JSON 書き出しは常に BOM なし UTF-8。
6. **軽量ループ ＆ ハード上限**: 1 試行は `check_candidate.py` 1 回。同じ問題 ID が 3 回で収束しない／1 段階の修正試行 4 回／独立 QA 2 回／全段階手戻り 6 回に達したら停止し、致命傷がなければ `known_issues` を残して次段階へ進む。

---

## 5 段階フロー（`mode: humanoid`）

| 段階 | 目的 | 確定ファイル（SSoT） | ゲート | 詳細 |
| :--- | :--- | :--- | :--- | :--- |
| **1. 入力の前処理＆比例自動算出** | 背景透過（エッジ除染）・ランドマーク計測・`proportions` & 肌色モデル自動算出 | `01_input/front_rgba.png`, `01_input/landmarks.json`, `character_config.json` | Gate 0 | [stage1_input.md](./references/stage1_input.md) |
| **2. 生成＆v2 正規化** | Idol（既定）or TripoSplat で 2〜4 シード生成 → Idol 安全ピッチ・過大スプラット除去・孤立塊除去 | `02_gen/chosen.ply`, `02_gen/choice.md` | 数値（点数・NaN・高さ・健康指標） | [stage2_generate.md](./references/stage2_generate.md) |
| **3. 全体の整理** | 計測診断（輪郭・3D 厚み）→ 輪郭の再最適化と姿勢補正（必要時のみ）→ ゴミ除去＆肌色クリーン（形不変） | `03_body/body.ply` | Gate 1 | [stage3_body.md](./references/stage3_body.md) |
| **4. 顔の調整（必須）** | 適応 Lab 肌マスク＆ランドマーク基準対称フィット → 動く目・まぶた → 動く口 | `04_face/head_base.ply`, `04_face/eyes/`, `04_face/mouth/` | Gate 2 | [stage4_face.md](./references/stage4_face.md) |
| **5. リグ付け（必須）** | ボーン・調和 DQS・19 動作診断・4d/4c/4e・最終動画・`v1/` 凍結 | `05_rig/v1/`, `05_rig/check.mp4` | Gate 3・Gate 4 | [stage5_rig.md](./references/stage5_rig.md) |

- **静止プロップ（`mode: static_prop`）**: Stage 1〜3 → `build_static_prop.py` → `v1_prop/`（[static_prop.md](./references/static_prop.md)）。
- **特殊条件**（眼鏡・長髪・マント・背面資料・262k）: [character_conditions.md](./references/character_conditions.md)。
- **個別パーツ移設**（顔幅 `< 120 px` 等）: [part_swap.md](./references/part_swap.md)。
- **パッケージ仕様・下流連携**: [package_v1_spec.md](./references/package_v1_spec.md) / [options.md](./references/options.md)（`v1/` 契約は `gs-modeling` と完全互換）。

---

## 作業フォルダ構成（SSoT）

```text
<work>/
  character_config.json    # Stage 1 で landmarks.json から proportions & derived_skin_2d を自動反映
  01_input/   front_raw.png, front_rgba.png, landmarks.json
  02_gen/     seeds/seed_<n>.ply, seeds/seed_<n>.meta.json, seeds_sheet.png, chosen.ply, choice.md
  03_body/    body.ply（確定）, work/（途中候補）
  04_face/    head_base.ply（確定）, eyes/, mouth/, face_states.json
  05_rig/     v1/（凍結パッケージ）, check.mp4（確定ウェイト＆ケージで撮影）
  outputs/    段階内の中間ファイル（step2_skeleton.json, step5_merged.ply 等）
  qa/         views/<段階>/, face_design_compare.png, attempt_log.md, gate_<n>.json, stage_<n>_handoff.md
```

---

## 標準実行チャート（1 本道）

1. **Stage 1（Gate 0）**:
   - `step0_prep_image.py`（または難背景時は `step0_matte_comfy.py`）→ `01_input/front_rgba.png`
   - `gate0_check_input.py` → `measure_landmarks.py` → `01_input/landmarks.json`
   - **`derive_config_from_landmarks.py --config character_config.json --write`**
2. **Stage 2**:
   - `step0_generate_ply.py --config character_config.json --seeds 46,102`
   - `step1_normalize.py <raw.ply> 02_gen/seeds/seed_<n>.ply`（過大スプラット・孤立塊を同時クリーン）
   - `render_views.py` + `make_sheet.py` → `02_gen/chosen.ply`
3. **Stage 3（Gate 1 — 3DGS ネイティブ整理・局所押し引き禁止）**:
   - `render_views.py` + `face_metrics.py`（`character_config.json` の CIE Lab 肌モデル使用）+ `verify_gate.py --gate 1` で姿勢・輪郭・3D 厚み・ゴミを診断
   - 正面の輪郭に有意な差があり、斜め・真横・背面の立体が健全な場合は、必要に応じて [Stage 3 の輪郭再最適化](./references/stage3_body.md) を行う。大きな造形破綻は Stage 2 のシード選定・入力前処理へ戻す。
   - 姿勢傾きが閾値超のときだけ `correct_posture.py`（全体せん断 `det J = 1`）を実行し、浮遊片除去（`remove_detached.py`）＋色のみの肌クリーン（`clean_face_skin.py`）→ `03_body/body.ply` → `verify_gate.py --gate 1`
4. **Stage 4（Gate 2）**:
   - `step2_fit_skeleton.py`（自動比例・適応 Lab 肌マスク・左右対称アンカー）→ `step3_carve_sockets.py`（`04_face/head_base.ply` 同期）→ `step4_generate_eyeballs.py` → `step4b_eyelid_shell_test.py` → `step5_merge_ply.py` → `procedural_mouth.py`
   - `render_face_design_compare.py` → `validate_rig_qa.py` → `verify_gate.py --gate 2`
5. **Stage 5（Gate 3 → 4b/4d/4c/4e → Gate 4 → 凍結）**:
   - `step7_build_v1_package.py` + Gate 3
   - `render_standard_qa_video.py --prepare-only` → `render_basic_motion_set.py`
   - 条件該当時: 4d (`rigidify_accessories.py`) → 4c (`refine_skin_weights.py --lock-labels`) → 4e (`rigidify_accessories.py` ケージ骨)
   - 確定 `--skin-bin` / `--cages` で `render_basic_motion_set.py` & `render_standard_qa_video.py` 撮影 → `verify_gate.py --gate 4` → `step7_build_v1_package.py` で `05_rig/v1/` 凍結
