---
name: gs-face-detail
description: IDOL / gs-modeling-v3 のリグ前の静的3DGSで、正面原画と対応を確認した顔の局所色を補正し、編集済みPLYと多視点比較を作る。
---

# 顔の部分補正

入力は同じ v3 出力の `final.ply`（バイナリ、頂点のみ、DC色）、`qa.json`（正投影）、`run.front` の原画。Python で numpy、scipy、Pillow、plyfile を使う。既存リグ・動画・高次SHは対象外。

1. 原画と登録済み正面を比較し、輪郭や奥行きの誤差、色汚れ、投影ずれを分ける。横原画があれば同じ尺度で鼻筋・唇・顎を目視照合する。横原画は検証用。正面から横顔を推定しない。形状が原因なら保留する。
2. 下記 JSON を実測値に置換する。最初に `patches: []` で実行すると未変更の比較が得られる。正面タイル内の座標を `focus.xy + (uv - (size-1)/2) * span/size` で登録画素に戻す。奥行きは `(xyz @ basis.T) * pixels_per_unit + origin` の第3成分で手前が正。顔の表面に限定する。
3. 肌、左右の目、眉、鼻、口を混ぜず、同じ部位の外接矩形 `[左,上,右,下]` を登録画素の `model` と原画画素の `front` で対応づける。内接楕円は互いに離す。髪・輪郭・遮蔽物を避け、ずれや表情差で対応が弱い場合は `confirmed: false`。自動検出はしない。可動アイ予定なら眼窩・瞼や動かす口を `protect`（正面の投影範囲ごと保護）、肌サンプル等を `lock_centers`（点中心を保護）に入れる。保護矩形は任意。静的な目の補正は別出力にする。

```json
{
  "qa_hash": "入力qa.jsonのSHA-256小文字",
  "focus": [32,32,0], "span": 64, "size": 384, "depth": [1,8],
  "protect": [[12,18,52,26]], "lock_centers": [],
  "patches": [
    {"part":"mouth","model":[22,39,42,47],"front":[23,41,43,49],"confirmed":false,"strength":0.6}
  ]
}
```

```sh
python -B skills/gs-face-detail/scripts/run.py work/model/pass work/model/detail --config work/model/detail.json
python -B skills/gs-face-detail/scripts/test_cli.py
```

出力先は新規ディレクトリ。投影に寄与する既存点の `f_dc_0..2` を、遮蔽と別角度での色変化を考慮して最小二乗で合わせる。`strength` は補正の反映率（0より大きく1以下、省略時1）。不透明領域・倍率・色・可視性の条件を満たさない部位は見送る。対象ゼロなら元PLYを複製する。

保存した `final.ply` の再描画 `compare.png`（上が元、下が補正、0/±45/±90度）で顔立ち・色にじみ・髪・輪郭を原画と見比べる。`report.json` の変更ID・誤差だけで採用しない。悪化時は元入力から範囲や強度を絞る。点順と形状は維持するが、色によってリグの肌判定が変わる。採用時は出力の `qa.json` と原画を一緒に使い、計画の複製で部品IDと相対パスを照合し `source_ply_hash` を新しい `final_hash` に更新する。gs-rig-v3 で再構築し、視線・ウインク・閉眼を目視する。
