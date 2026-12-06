# 段階 4: 顔の調整（Gate 2・必須）

- 入力: `03_body/body.ply`, `01_input/landmarks.json` → 出力（確定）: `04_face/head_base.ply`, `04_face/eyes/`, `04_face/mouth/`, `04_face/face_states.json`
- 順序: `step2_fit_skeleton.py`（v2 適応 Lab 肌マスク＆ランドマーク基準対称フィット）→ `step3_carve_sockets.py` → `step4_generate_eyeballs.py` → `step4b_eyelid_shell_test.py` → `step5_merge_ply.py` → `procedural_mouth.py` → `render_face_design_compare.py` → `validate_rig_qa.py` → Gate 2

## v2 プロシージャル顔フィットの仕組み
- **スタイル自動判定 ＆ 3D 眼間スケール同期**: `eye_presets.py`（`classify_eye_style_from_2d`）が 2D 原画と `D_eye` から `doll`（デフォルメ）・`anime_sharp`（高頭身セルアニメ）・`realistic`（陰影・テクスチャのあるリアル調）を自動判定し、`step2_fit_skeleton.py` が実 3D 顔幅・眼窩間隔に合わせて `eye_geometry` を `step2_skeleton.json` へ保存して後続全工程と同期する。
- **適応 CIE Lab 肌色マスク ＆ 頭頂装飾の 3D Z 補正**: 固定の白肌 RGB 閾値を廃止し、`derived_skin_2d` から褐色肌・髭あり・前髪ありの顔でも正確に顔肌を抽出する。角・枝角・高い帽子等で 2D と 3D の頭頂高比率がズレるキャラでも、3D 頬骨〜両眼ソケット帯から `eye_z_range` を自動補正する。
- **前方飛び出しゼロの対称シーティング ＆ スタイル別眼球ドーム**: 左右眼の深さ合わせ（`[SymDepth]`）は決して頬面より手前（`-Y`）へ引き出さず深い側へ揃える。眼球ドーム曲率は `doll=0.55`・`anime_sharp=0.68`・`realistic=0.88` とまぶた投影で一致させ、白目の頬漏れやアイライン埋没を防ぐ。
- **ソケット・まぶた・鼻下安全口元の適応化**: `realistic` では明るい頬クッションや白浮きを防いで眼窩の自然な陰影を保持し、`procedural_mouth.py` は 3D 鼻先より確実に下側のみを探索かつ口周囲トーン（髭・陰影含む）に馴染ませる。

## 目のスタイルプリセット（`eye_style`）
- `doll`（チビ／ドール）、`anime_sharp`（切れ長・鋭いアニメ目）、`realistic`（リアル寄り）、`custom`（[eye_style_guide.md](./eye_style_guide.md)）。
- 上まつ毛は `head_base.ply` に焼き込まず、`step4b_eyelid_shell_test.py`（`always_draw_lash=True`）の単一ソースで全フレーム統一描画する。

## 動く口
- [procedural_mouth.py](../scripts/procedural_mouth.py)（`closed`, `smile`, `A`, `I`, `U`, `E`, `O`）。口パーツは `w_mouth_anchor` で顎肌 DQS に追従させる。

## 確定時（必須チェック）
1. **目元超拡大 50/50 比較**: `python scripts/render_face_design_compare.py --config character_config.json` → `qa/face_design_compare.png` を確認。
2. **まぶた 5 項目機械チェック**:
   ```powershell
   python scripts/validate_rig_qa.py --orig-ply 03_body/body.ply --master-ply outputs/step5_merged.ply --skeleton outputs/step2_skeleton.json --config character_config.json --out-json qa/eyelid_qa.json
   ```
3. `verify_gate.py --gate 2` → セルフチェック Gate 2 → 独立ブラインド QA → `04_face/head_base.ply` 確定同期 ＆ `qa/stage_4_handoff.md`。
