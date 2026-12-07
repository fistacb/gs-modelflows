# 段階 3: 全体の整理（Gate 1 — 3DGS ネイティブ整理・局所押し引き禁止）

- 入力: `02_gen/chosen.ply`, `01_input/landmarks.json`, `character_config.json` → 出力（確定）: `03_body/body.ply`
- **形状補正の方針**: 輪郭補正は、立体が健全な候補に対する 3DGS の再最適化で行う。メッシュ的な局所押し引き（顔の輪郭ワープ・鼻や顎の押し出し）は禁止。大きな造形破綻は **Stage 2 のシード選定・入力前処理へ戻す**。

## 1. 先行計測 ＆ 現状目視（必須）
1. `02_gen/chosen.ply` に対して固定撮影（`render_views.py`：`0° / ±35° / +60° / 90° / 180°`）を実行し、姿勢・輪郭・3D 厚み・浮遊片を目視確認する。
2. 統一計測モジュール [face_metrics.py](../scripts/face_metrics.py)（Stage 1 の `character_config.json` 内 `derived_skin_2d` CIE Lab モデルを使用・計測専用）および `verify_gate.py --gate 1` で数値診断する：
   ```powershell
   python scripts/face_metrics.py --ply 02_gen/chosen.ply --design 01_input/front_rgba.png --design-landmarks 01_input/landmarks.json --config character_config.json --out-json qa/face_metrics.json
   ```
   - `max_contour_width_err_pct`（原画との正面顔幅差）、`max_lr_asymmetry_pct`（左右非対称）、`cheek_wrap_pct` / `face_depth_span_pct`（平面張り付き板顔でないか）を確認する。
   - ここで造形が大きく破綻している場合（板状の平面顔、明らかな顔幅・左右破綻）は、Stage 3 で無理に変形せず **Stage 2 の別シードを選ぶ**。

## 2. 輪郭の再最適化（必要時のみ）

1. **適用判定**: 原画と候補を固定したカメラ・共通尺度で正面比較し、気になる部位の輪郭を重ね、差の位置と大きさを記録する。顔は `face_metrics.py` の正面顔幅差も参照する。透過マスクの欠けや位置合わせだけで説明できる差は、入力や比較条件を先に直す。輪郭が許容範囲ならこの工程を省く。板状の顔や袖と胴の大きな癒着など、参照に使う立体自体が崩れている場合は Stage 2 へ戻す。
2. **範囲の選択**: 立体が健全で正面輪郭に有意な差が残る場合、[optimize_head_3dgs.py](../scripts/optimize_head_3dgs.py) を使う。頭部の差には胴体を固定する `--mode head` を使い、全身の輪郭に差が及ぶ場合に限り全スプラットを再構築する `--mode full` を検討する。正面は透過原画、他の角度は補正前モデルのレンダーを立体の参照にする。単一正面画では側面・背面の原画一致は検証できない。
3. **候補の作成**: 作業フォルダをカレントディレクトリにし、CUDA 対応 PyTorch と gsplat 1.5 を備えた Python で実行する。元の `02_gen/chosen.ply` を保管し、候補と評価 JSON を別名で書き出す。

   ```powershell
   python "<skill_dir>/scripts/optimize_head_3dgs.py" --mode head --ply 02_gen/chosen.ply --design 01_input/front_rgba.png --landmarks 01_input/landmarks.json --config character_config.json --out-ply 03_body/work/contour_head.ply --out-json 03_body/work/contour_head.json
   ```

4. **採否**: 補正前を基準に固定したカメラで、正面の輪郭差と、斜め・真横・背面の厚み、穴、浮遊片、首と襟の接合を比較する。全身モードでは袖・手指・装飾の欠損と接地も確認する。評価 JSON のカメラ合わせ時の IoU は位置合わせ用なので、補正の採否は共通条件での前後比較で判断する。正面輪郭が改善し、他の視点に破綻が増えず、Gate 1 の数値検査を通るものだけを次の整理工程へ渡す。採用できなければ元候補を保持し、必要に応じて Stage 2 に戻る。修正はスキルの試行上限内で行い、採否と理由を段階の引き継ぎに残す。

## 3. 必要な整理のみ実施（Before/After 比較必須）
1. **姿勢（全体せん断のみ）**:
   - 真横 90° で体幹の傾きが `±8°` 超、または靴底 `±3°` 超のときだけ [correct_posture.py](../scripts/correct_posture.py) を実行する（`det J = 1` の大局せん断＋`splat_ops.transform_gaussians` で共分散を同時更新）。
2. **浮遊片・背景残りの除去**:
   - 髪・肩周りの孤立した浮遊塊・背景ポケット残りを [remove_detached.py](../scripts/remove_detached.py) 等で除去する。
3. **肌の色ムラ・線画シミ整理（色のみ・形不変）**:
   - 顔の肌ムラ・顎下に焼き付いた暗い 2D 線画シミのみ [clean_face_skin.py](../scripts/clean_face_skin.py)（`--config character_config.json` 指定）で整理する。
   - `clean_face_skin.py` は `f_dc_0..2` のみを変更し、座標・共分散・不透明度・元の立体陰影は一切変更しない。

## 4. リグ前提チェック ＆ 確定（Gate 1）
- 腕が体幹から離れていて癒着がない、足が `Z = 0` に接地、両足が繋がっていない。
- `verify_gate.py --gate 1`（`--config character_config.json` 指定）PASS ＋ セルフチェック Gate 1 ＋ 独立ブラインド QA → `03_body/body.ply` 確定 ＆ `qa/stage_3_handoff.md` 作成。
