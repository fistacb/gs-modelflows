---
name: gs-relight
description: >-
  Physics-inspired relighting for 3D Gaussian Splatting (3DGS) .ply assets without retraining.
  Estimates outward PCA surface normals and ambient occlusion, applies linear-space hemispheric,
  directional key, rim, and point lights (plus optional automatic emissive gem glow) with ACES
  Filmic tone mapping while keeping geometry (xyz, scale, rot, opacity) 100% unchanged.
---

# `gs-relight` — 3DGS リライティング＆環境調和スキル

## 目的
既存の 3D ガウシアンスプラット（`.ply`）に対し、**再学習なし・ジオメトリ完全不変（`xyz / scale / rot / opacity` 不変、`f_dc_0..2` のみ更新）**で、シーンに合わせた照明（夕焼け・月夜・松明・森の木漏れ日・宝石の自己発光＆点光源）を数秒で適用する。

---

## コア仕組み（[relight_ply.py](./scripts/relight_ply.py)）

1. **曲面法線推定（分岐四肢対応）**:
   - 不透明スプラットから kNN PCA で局所法線を算出し、中距離近傍（`k=64`）重心方向で外向き符号を統一（左右の脚・腕・指・フード内側でも反転しない）＋近傍多数決スムージング。
2. **接地影 ＆ 局所 AO**:
   - 底面（`Z_min`）付近の接地影と局所凹部の遮蔽影を算出。
3. **Linear RGB 照明計算 ＋ ACES Filmic トーンマッピング**:
   - sRGB → Linear 変換＋ソフト・デライティング後に、半球環境光（空＋地面照り返し）・ラップランバート主光源・リムライト・点光源を物理加算し、ACES Filmic で白飛びを抑えて sRGB へ戻す。
4. **自動自己発光＆点光源（`--auto-emissive-cyan`）**:
   - 胸や武器の青い宝石などのシアン発光体を自動クラスタ検出し、暗所でも輝かせつつ周囲の鎧・顔・手へ距離減衰付きの青い点光源を当てる。

---

## 実行コマンド例

```powershell
# プリセット: sunset | moonlight | torch | forest
python scripts/relight_ply.py \
  --ply work/my-char/master.ply \
  --out work/my-char/relit_moonlight.ply \
  --preset moonlight \
  --auto-emissive-cyan \
  --blend-original 0.12
```

- **アニメ調キャラ（薄いマント・白肌）**: `--blend-original 0.15` 程度で元の鮮やかな肌色・瞳の色を保ちつつ環境光を馴染ませる。
- **写実・ファンタジーキャラ（鎧・毛皮・発光装飾）**: `--auto-emissive-cyan --blend-original 0.10` で重厚な陰影と発光演出を強調。
- **`gs-stage` との連携**: ステージのテーマ（夕焼け・洞窟・森林・夜景）に合わせたプリセットをキャラへ当ててから配置すると、シーンとの一体感が大きく向上する。
