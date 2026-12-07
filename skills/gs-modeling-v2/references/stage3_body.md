# 段階 3: 全体の整理（Gate 1 — 3DGS ネイティブ整理・局所押し引き禁止）

- 入力: `02_gen/chosen.ply`, `01_input/landmarks.json`, `character_config.json` → 出力（確定）: `03_body/body.ply`
- **最重要原則**: **3DGS に対してメッシュ的な局所押し引き（顔の輪郭ワープ・鼻や顎の押し出し）を行わない**。ガウススプラットを局所的に押し引きすると楕円体共分散の破綻・隙間・斜め視点の歪みを招くため、顔や体の大きな造形が原画と合わない場合は Stage 3 で捏造せず **Stage 2 のシード選定・入力前処理へ戻す**。

## 1. 先行計測 ＆ 現状目視（必須）
1. `02_gen/chosen.ply` に対して固定撮影（`render_views.py`：`0° / ±35° / +60° / 90° / 180°`）を実行し、姿勢・輪郭・3D 厚み・浮遊片を目視確認する。
2. 統一計測モジュール [face_metrics.py](../scripts/face_metrics.py)（Stage 1 の `character_config.json` 内 `derived_skin_2d` CIE Lab モデルを使用・計測専用）および `verify_gate.py --gate 1` で数値診断する：
   ```powershell
   python scripts/face_metrics.py --ply 02_gen/chosen.ply --design 01_input/front_rgba.png --design-landmarks 01_input/landmarks.json --config character_config.json --out-json qa/face_metrics.json
   ```
   - `max_contour_width_err_pct`（原画との正面顔幅差）、`max_lr_asymmetry_pct`（左右非対称）、`cheek_wrap_pct` / `face_depth_span_pct`（平面張り付き板顔でないか）を確認する。
   - ここで造形が大きく破綻している場合（板状の平面顔、明らかな顔幅・左右破綻）は、Stage 3 で無理に変形せず **Stage 2 の別シードを選ぶ**。

## 2. 必要な整理のみ実施（Before/After 比較必須）
1. **姿勢（全体せん断のみ）**:
   - 真横 90° で体幹の傾きが `±8°` 超、または靴底 `±3°` 超のときだけ [correct_posture.py](../scripts/correct_posture.py) を実行する（`det J = 1` の大局せん断＋`splat_ops.transform_gaussians` で共分散を同時更新）。
2. **浮遊片・背景残りの除去**:
   - 髪・肩周りの孤立した浮遊塊・背景ポケット残りを [remove_detached.py](../scripts/remove_detached.py) 等で除去する。
3. **肌の色ムラ・線画シミ整理（色のみ・形不変）**:
   - 顔の肌ムラ・顎下に焼き付いた暗い 2D 線画シミのみ [clean_face_skin.py](../scripts/clean_face_skin.py)（`--config character_config.json` 指定）で整理する。
   - `clean_face_skin.py` は `f_dc_0..2` のみを変更し、座標・共分散・不透明度・元の立体陰影は一切変更しない。

## 3. リグ前提チェック ＆ 確定（Gate 1）
- 腕が体幹から離れていて癒着がない、足が `Z = 0` に接地、両足が繋がっていない。
- `verify_gate.py --gate 1`（`--config character_config.json` 指定）PASS ＋ セルフチェック Gate 1 ＋ 独立ブラインド QA → `03_body/body.ply` 確定 ＆ `qa/stage_3_handoff.md` 作成。
