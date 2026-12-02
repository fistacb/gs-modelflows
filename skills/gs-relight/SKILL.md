---
name: gs-relight
description: >-
  Physics-inspired relighting for 3D Gaussian Splatting (3DGS) .ply assets without retraining.
  Estimates smooth outward surface normals, 3D voxel self-shadowing, and exterior-only rim
  visibility, supporting both `--style anime` (cel-soft clean shadows, hue-preserved tinting)
  and `--style realistic` (PBR-inspired fantasy shading + optional auto-emissive gem glow),
  while keeping geometry (xyz, scale, rot, opacity) 100% unchanged.
---

# `gs-relight` — 3DGS リライティング＆環境調和スキル

## 目的
既存の 3D ガウシアンスプラット（`.ply`）に対し、**再学習なし・ジオメトリ完全不変（`xyz / scale / rot / opacity` 不変、`f_dc_0..2` のみ更新）**で、シーンに合わせた照明（夕焼け・月夜・松明・森の木漏れ日・宝石の自己発光＆点光源）を数秒で適用する。

---

## コア仕組み（[relight_ply.py](./scripts/relight_ply.py)）

1. **曲面法線推定（分岐四肢＋信頼度ベース外向き融合）**:
   - 不透明スプラットから kNN PCA で局所法線を算出し、下半身は左右分岐スライス中心・上半身は水平円筒中心（`dz=0`）で外向き符号を統一＋信頼度ブレンド＋近傍スムージングにより、薄い布やアニメ顔でのあざ・斑点を防止。
2. **3D ボクセル簡易セルフシャドウ ＆ 内壁リム除外**:
   - スプラットを 3D ボクセル占有グリッドへ投影し、光源方向へのレイマーチで**フードのひさしやマントが落とす本物のソフトセルフシャドウ**を算出。
   - 同時に法線外向きへのレイマーチで「外周シルエット」と「フード内側・マント裏地などの凹空間」を判別し、**凹空間へのリムライト誤加算（煤け・霞み）を完全除外**。
3. **スタイル別シェーディング（`--style anime` / `--style realistic`）**:
   - **`--style anime`（アニメ調・イラスト由来キャラ向け）**:
     - 顔面の過度な円柱シェーディングを緩和し、滑らかなトゥーンランプ＋彩度保持の澄んだ影色ティント（ローズ紫・藍紫・青緑など）＋輝度ベース ACES で、肌や明るい衣装が灰黒く濁らない。
   - **`--style realistic`（リアル調・ファンタジー鎧キャラ向け・デフォルト）**:
     - Linear RGB 空間の半球環境光（空＋地面照り返し）・ラップランバート主光源・外周リムライト・点光源を物理加算＋ ACES Filmic トーンマップで重厚な立体感を表現。
4. **自動自己発光＆点光源（`--auto-emissive-cyan`）**:
   - 胸や武器の青い宝石などのシアン発光体を自動クラスタ検出し、暗所でも輝かせつつ周囲の鎧・顔・手へ距離減衰付きの青い点光源を当てる。

---

## 実行コマンド例

```powershell
# アニメ調キャラ（フード・マント・明るい肌・イラスト調）
python scripts/relight_ply.py \
  --ply work/hood-01/05_rig/v1/master.ply \
  --out work/hood-01/relit_sunset.ply \
  --preset sunset \
  --style anime

# 写実・ファンタジーキャラ（鎧・毛皮・発光宝石）
python scripts/relight_ply.py \
  --ply work/hood-01/master.ply \
  --out work/hood-01/relit_moonlight.ply \
  --preset moonlight \
  --style realistic \
  --auto-emissive-cyan
```

- **プリセット**: `sunset` / `moonlight` / `torch` / `forest`
- **`gs-stage` との連携**: ステージのテーマ（夕焼け・洞窟・森林・夜景）に合わせたプリセット＆スタイルをキャラへ当ててから配置すると、シーンとの一体感が大きく向上する。
