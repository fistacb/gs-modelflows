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
2. **顔の輪郭・横顔 E ライン（4 フェーズ標準手順）**:
   - **Phase 1（部位分離）**: `correct_face_contour.py` / `correct_face_depth.py` は適応肌モデル（色度許容 Lab/RGB）で**前面の顔肌のみ**を計測し、前髪・首・襟の混入による波打ち・誤計測を防ぐ。
   - **Phase 2（大局輪郭：`correct_face_contour.py`）**: 2D 原画の縦横比（目〜顎比）と左右の頬〜顎幅に合わせ、顎裏〜首まで一体で滑らかに変形しつつ **`splat_ops.transform_gaussians`（共分散 `rot / scale` 同時更新・ヤコビアン `det_min >= 0.35`）** で面の滑らかさを保つ。
   - **Phase 3（2 層マルチスケール深度：`correct_face_depth.py`）**:
     - **Layer A（低周波：額・頬・顎の丸みと E-line）**: 広い平滑化（`gf_low = 1.15`）＋累積移動量上限（`0.24 * S`）で面をガタつかせずに整える。
     - **Layer B（高周波：鼻筋〜鼻先の正中帯のみ）**: 細い正中帯（`gf_nose = 0.55`）で団子鼻を直線的な鼻筋へ整え、最後に **`transform_gaussians`** でスプラットの向き・スケールも追従させる。
   - **Phase 4（検証ゲート）**: ヤコビアン健全性（`det_min >= 0.35`）・残差・**`0° / +35° / +60°` の Before/After 比較画像の目視**を確認し、二重顎・面のガタつき・鼻潰れがないことを確認してから採用する（悪化時は即リバート）。
3. **ゴミ除去・肌クリーン**:
   - 髪・肩周りの浮遊塊・背景ポケット残りは `remove_detached.py` 等で除去。
   - 顔の肌ムラ・顎下のシミ帯のみ `clean_face_skin.py` で整理（形は変えない）。

## 3. リグ前提チェック ＆ 確定（Gate 1）
- 腕が体幹から離れていて癒着がない、足が `Z = 0` に接地、両足が繋がっていない。
- `verify_gate.py --gate 1` PASS ＋ セルフチェック Gate 1 ＋ 独立ブラインド QA → `03_body/body.ply` 確定 ＆ `qa/stage_3_handoff.md` 作成。
