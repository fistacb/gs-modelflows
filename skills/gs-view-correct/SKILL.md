---
name: gs-view-correct
description: gs-modelflows のリグ付き 3DGS 歩行スプライトで、カメラの水平角に応じた作画補正を指定し、補正なしと比較する。モデル全体の修正、リライト、スタッキング、既に焼いた PLY や anim.json の補正には使わない。
---

# カメラ別の作画補正

歩行モーションと素材を維持し、指定したカメラ角度でだけリグの局所回転を足す。

1. 対象の `v1/rig_skeleton.json` を確認し、直したい見え方と実在する骨を一つ選ぶ。たとえば「斜めのときだけ顔を見やすくする」なら、まず `head`。髪の骨がなければ、頭と独立した髪の補正はできない。
2. [head-turn.json](assets/head-turn.json) を作業出力へコピーして編集する。角度は `--directions` と同じ水平角。各キーの `rot_deg` は局所 XYZ 度数で、省略した骨はそのキーで補正なし。キー間は 360° 周期で滑らかにつながる。必要なら正面・真横などに `{}` を置き、影響を限定する。
3. 補正の値を確認する。 `python skills/gs-view-correct/scripts/view_correct.py <profile.json> --yaw -45 0 22.5 45 90`。
4. 補正なしとありを、同じ `--directions`・フレーム数・画角・スタイルで別の出力先へレンダーする。輪郭と顔を比べ、関係ない方向で補正が入っていないことを確認する。

## レンダー

試作は `--char-v1` の組み込み歩行ループと `vork` のみ対応。元のリグ・PLY・モーションには書き込まない。

リポジトリ直下で実行する。グローバルに既に導入している場合は、新しいフラグを使う前に `gs-to-sprite` と `gs-view-correct` の両方を同じ版にそろえる。

```bash
python skills/gs-to-sprite/scripts/render_hd2d_sprites.py \
  --char-v1 path/to/v1 --backend vork \
  --directions left:-45,front:0,right:45,side:90 --num-frames 4 \
  --view-correct-profile skills/gs-view-correct/assets/head-turn.json \
  --out-dir work/view-correct/with --job-name view_correct_with
```

対照版は同じコマンドから `--view-correct-profile` を除き、`--out-dir work/view-correct/base --job-name view_correct_base` に変更する。方向を横断するクロップのため、補正の影響でスプライトシート全体の余白が動くことがある。正面の一致判定にはクロップ前の画像か PLY を使う。

ピッチ別・フレーム別のキー、拡縮、ボーン追加、リアルタイムのシェーダー補正は未対応。

実装を変更した場合は、リポジトリ直下で `python skills/gs-view-correct/scripts/check_view_correct.py` を実行する。GPUなしで補正前後のPLYとレンダーCLIの接続を検証する。
