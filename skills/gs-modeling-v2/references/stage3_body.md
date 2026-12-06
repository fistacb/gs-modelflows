# 段階 3: 全体の整理（Gate 1 — 計測先行・無条件ワープ禁止）

- 入力: `02_gen/chosen.ply`, `01_input/landmarks.json` → 出力（確定）: `03_body/body.ply`
- **最重要原則**: **「計測・目視して本当に破綻している部位だけ触る」**。Idol 生成モデルは元の顔立体・輪郭が良好なことが多いため、`correct_face_contour.py` や `correct_face_depth.py` を無条件に掛けて壊さないこと。

## 1. 先行計測 ＆ 現状目視（必須）
1. `02_gen/chosen.ply` に対して固定撮影（`render_views.py`：`0° / +35° / +60° / 90° / 180°`）と `verify_gate.py --gate 1` を実行し、現状の姿勢・輪郭・横顔・ゴミを把握する。
2. 輪郭・横顔のずれはまず `--check-only` で数値確認する：
   ```powershell
   python scripts/correct_face_contour.py --ply 02_gen/chosen.ply --design 01_input/front_rgba.png --design-landmarks 01_input/landmarks.json --out-ply 03_body/work/tmp.ply --check-only
   python scripts/correct_face_depth.py --ply 02_gen/chosen.ply --design-landmarks 01_input/landmarks.json --profile-style auto --check-only --out-json qa/face_depth_check.json
   ```

## 2. 問題がある部位だけ補正（Before/After 比較必須）
1. **姿勢**: 真横 90° で体幹の傾きが `±8°` 超、または靴底 `±3°` 超のときだけ [correct_posture.py](../scripts/correct_posture.py) を実行。
2. **顔の輪郭・横顔 E ライン**:
   - `correct_face_contour.py`（`z_ratio_err <= 12%` かつ `median_width_err <= 15%` なら自動スキップ）と `correct_face_depth.py`（`init_mean_pct <= 12%` なら自動スキップ）は**自動ヘルスガード付き**。
   - 基準内なら変形せず素通しする。実際に変形した場合（TripoSplat の平たい顔など）は、**必ず `0° / +35° / +60°` の Before/After 比較画像を目視し、顎膨れ・鼻潰れ等の悪化がないことを確認してから採用する**（悪化したら即リバート）。
3. **ゴミ除去・肌クリーン**:
   - 髪・肩周りの浮遊塊・背景ポケット残りは `remove_detached.py` 等で除去。
   - 顔の肌ムラ・顎下のシミ帯のみ `clean_face_skin.py` で整理（形は変えない）。

## 3. リグ前提チェック ＆ 確定（Gate 1）
- 腕が体幹から離れていて癒着がない、足が `Z = 0` に接地、両足が繋がっていない。
- `verify_gate.py --gate 1` PASS ＋ セルフチェック Gate 1 ＋ 独立ブラインド QA → `03_body/body.ply` 確定 ＆ `qa/stage_3_handoff.md` 作成。
