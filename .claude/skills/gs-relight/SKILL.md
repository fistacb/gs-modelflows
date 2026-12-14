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
     - フード奥など点群法線が横倒れしやすい顔領域に対し、滑らかな楕円球面アニメ顔法線＋目領域保護（`eye_zone`）を適用し、頬の灰色ブロック影や目の黒ずみを防止。
     - **`--face-protect <0.0-1.0>`（既定 `1.0`）**: 顔保護強度を制御可能。夜のランタンなど点光源シーン（`--preset night_ambient --ambient-scale 0.08` 等）で顔がのっぺり浮くのを防ぎたい場合は `0.4〜0.6` を指定すると、目の黒ずみを防ぎつつランタン側から反対側へ自然な明暗が乗る。
     - 滑らかなトゥーンランプ＋彩度保持の澄んだ影色ティント＋輝度ベース ACES で、肌や明るい衣装が灰黒く濁らない。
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
# 夜のランタン等の暗い点光源シーン（顔保護を 0.5 に下げて自然な明暗を乗せる）
python scripts/relight_ply.py \
  --ply work/hood-01/05_rig/v1/master_v1b.ply \
  --out work/hood-01/relit_night_lantern.ply \
  --preset night_ambient \
  --style anime \
  --ambient-scale 0.08 \
  --face-protect 0.5
```

- **プリセット**: `sunset` / `moonlight` / `torch` / `forest` / `night_ambient`
- **主な追加引数**: `--face-protect <0.0-1.0>`（既定 `1.0`）/ `--ambient-scale <float>`（既定 `1.0`）/ Python API の `world_point_lights=[{"pos": [...], "color": [...], "strength": ..., "radius": ...}]`
- **`gs-stage` との連携**: ステージのテーマ（夕焼け・洞窟・森林・夜景）に合わせたプリセット＆スタイルをキャラへ当ててから配置すると、シーンとの一体感が大きく向上する。

## マルチプロップ・ステージ＆動画リライト時の注意

- `relight_ply.py` は **単体の人型キャラクター（高さ約1m）** を前提に中心軸からの外向き法線と 88³ ボクセルを組む設計のため、**複数プロップを結合した広域ステージ（10m四方等）へ丸ごとかけると地面・建物の法線が崩れる**。
- ステージ全体をリライトする場合は、**①地面スプラットは法線 `(0, 0, +1)` 固定、②各プロップは配置前の単体状態で外向き法線を算出して配置回転行列で回す、③キャラは静止アニメ法線を毎フレームの実ワールド位置・`char_yaw` で回してステージと同じ太陽・環境光・3D点光源でシェーディングする** 構成にする。
- `vork` の2パス（全体＋キャラ単体）16-bit深度で背景分離・水彩ポストをかける場合は、`vork` 深度の確率的ジッタでマスクに穴が開かないよう **深度へ 5×5 メディアンフィルタ＋マスクのモルフォロジー閉処理** を入れ、透過空ピクセル（`depth == 0.0`）を手前遮蔽と誤判定しない符号付き遮蔽判定を使う。
