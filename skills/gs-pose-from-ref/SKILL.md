---
name: gs-pose-from-ref
description: >-
  Transfer a human/character pose from a single 2D reference image (photo or illustration)
  onto a rigged 3D Gaussian Splatting (3DGS) character package (`v1/`). Extracts 17 COCO
  keypoints on GPU via torchvision Keypoint R-CNN (with optional manual JSON keypoint/angle
  overrides), lifts 2D limbs to 3D via foreshortening & torso yaw estimation, solves
  twist-free anatomical FK rotations, applies Harmonic DQS skinning with automatic Z=0
  grounding, and renders a multi-view side-by-side QA sheet via `vork`.
---

# `gs-pose-from-ref` — 参考画像 1 枚からの 3DGS ポーズ転写スキル

## 目的
1 枚の参考画像（写真・イラスト・ポーズ集・アクションカット）から人物の骨格ポーズを自動抽出し、**リギング済み 3DGS キャラクター（`gs-modeling` の `v1/` パッケージ）へ数秒でポーズ転写**する。

---

## パイプライン構成（[pose_from_ref.py](./scripts/pose_from_ref.py)）

1. **17 関節 2D キーポイント自動抽出（GPU / Keypoint R-CNN）**:
   - `torchvision` の `keypointrcnn_resnet50_fpn` で COCO 17 関節（鼻・目・耳・両肩・両肘・両手首・両腰・両膝・両足首）を検出し、骨格デバッグ画像（`ref_skeleton_debug.png`）を出力。
   - モデルキャッシュは `TORCH_HOME`（既定 `D:\3dgs-doll-poc\models\torch_cache`）へ保存し、C ドライブを圧迫しない。
   - 超デフォルメイラスト等で自動検出が不安定な場合は `--keypoints-json` で正規化 2D 座標（0..1）を直接渡せる。
2. **2D → 3D 姿勢リフト（体幹ヨー角・前傾・フォアショートニング推定）**:
   - 肩幅比・腰幅比から体幹のひねり（Yaw）を推定。
   - 画面上で短く見える四肢（カメラ方向へ突き出した腕・前に踏み出した脚）を解剖学的比率から 3D 奥行き成分へリフト（`--depth-sign` や `--depth-hints` で手前/奥の制御可能）。
3. **無ねじれ階層 FK ソルバー（Swing-only + 関節可動域クランプ）**:
   - 親から子へ最短回転（Swing Rotation）で各ボーンのローカル回転を算出し、太もも・上腕の不要な軸ねじれ（破綻原因）を防止。
   - 変形後に足元を自動で `Z = 0.0` に接地補正。
4. **Harmonic DQS スキニング ＋ `vork` マルチアングル QA シート**:
   - `gs-modeling` の最新 `harmonic_dqs.py`（マント保護対応）または既存 `skin_weights.npz` を使用して `posed.ply` と `pose_rotations.json` を出力。
   - `[参考画像（骨格付き） | 正面 0° | 斜め +35° | 横 90° | 後ろ 180°]` の 5 列比較 QA シート（`pose_transfer_qa.png`）を `vork` で自動生成。

---

## 実行コマンド例

```powershell
# 参考画像 1 枚から hood-01 へポーズ転写＋QA シート出力
python skills/gs-pose-from-ref/scripts/pose_from_ref.py \
  --ref-image work/pose_refs/cheerful_wave.png \
  --char-v1 work/hood-01/05_rig/v1 \
  --out-dir work/hood-01/pose_cheerful_wave

# 鏡像（左右反転）や強度調整・奥行きヒント付きでオルソンへ転写
python skills/gs-pose-from-ref/scripts/pose_from_ref.py \
  --ref-image work/pose_refs/hero_stance.png \
  --char-v1 work/オルソンv2/05_rig_v2/v2 \
  --out-dir work/オルソンv2/pose_hero_stance \
  --strength 0.90 \
  --mirror
```

### 主なオプション
- `--mirror`：参考画像のポーズを左右反転して転写。
- `--strength 0.0..1.2`：ポーズの誇張／控えめ調整（既定 `1.0`）。
- `--depth-scale 0.0..1.0`：フォアショートニングからの 3D 奥行きリフト強度（既定 `0.65`）。
- `--keypoints-json path.json`：2D 自動検出の代わりに手動/外部指定の 17 関節 JSON を使用。
- `--overrides-json path.json`：特定ボーンのオイラー角微調整を上書き適用。
- `--no-qa`：QA 比較シートのレンダリングをスキップして `.ply` のみ高速出力。

---

## 動画モーション転写 ＆ スプライト一気通貫（[pose_from_video.py](./scripts/pose_from_video.py)）

スマホの自撮り動画やフリー素材動画（MP4 / WebM / MOV / GIF）から FFmpeg でコマ抜きし、全フレーム GPU 骨格推定＋時間方向ガウシアン平滑化＋DQS 変形を行い、**並走比較 GIF** と **HD-2D 透過スプライトシート＆GIF（`--to-sprite`）** を一括出力します。

```powershell
python skills/gs-pose-from-ref/scripts/pose_from_video.py \
  --ref-video work/pose_ref_poc/videos/human_jumping_jacks.webm \
  --char-v1 work/hood-01/05_rig/v1 \
  --out-dir work/pose_ref_poc/hood_human_jj \
  --start 3.0 \
  --fps 8.0 \
  --max-frames 16 \
  --to-sprite \
  --sprite-size 128
```
