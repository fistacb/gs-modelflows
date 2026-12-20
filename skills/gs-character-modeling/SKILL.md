---
name: gs-character-modeling
description: 人型のイラストや三面図・四面図から、正面の見た目を優先して身体・衣装・髪・装飾を部品別に積み上げる計測式3D Gaussian Splatting。少女のドレスや和装キャラのようなレイヤー制作、横顔・目・口の局所修正、互換リグの部品検査と関節テストに使う。
---

# 人型キャラクターの計測モデリング

生成時の preview.png は正面・45度・側面・背面を共通縮尺で並べたCPUガウス合成。2倍解像度で深度順に合成する。大規模モデルでは python -m pip install numba で高速化できる。


## 形と投影方式を選ぶ

設計前に水平に切った輪の数と開口を確認する。開口のあるフード・マント、輪や紐、横向きの筒、目などの貼り模様、上下を閉じる断面、四面図からの色付けには [形の選択表と計測・投影・検査](references/surfaces.md) を使う。通常の parts に混在できる。実例ごとの追加スクリプトは不要。リグ確定前に scripts/inspect_surfaces.py で膝・肘・腕上げ・お辞儀の露出面を確認する。

## 計測と監査をビルドに含める

新規の部品は原画から部品別に白い前景・黒い背景の L マスクを作る。部品の意味や隠れた輪郭は原画と照合する。設計の parts 内では rows の代わりに次の形式を使える。

```json
{"id":"coat","layer":"outer","bone":"chest","color":"905010",
 "masks":["coat-front.png","coat-side.png"],"origin":120,"facing":-1,
 "anchors":[[12,24],[60,118],[102,204]]}
```

- anchors は同じ目印の [正面y, 側面y] を上から指定する。頭頂・顎・肩・腰・膝・足裏などで対応を取り、部品の採用範囲を覆う。高さを区間ごとに補間し、横幅は最初と最後の目印間の縮尺で換算する。origin は側面の奥行き原点の x、左向きは facing=-1。整列済みなら anchors を省略できる。
- heights 省略時は正面の全前景行を使う。分離した輪郭は部品を分ける。正面だけなら masks を1枚にし、部品ごとに depth_ratio（厚み÷横幅）を明示する。前後対称の推定になるので audit.json の estimated と背面未指定の部品を報告する。rows 直接指定は provided と記録される。
- 透明画素の色は自動で補う。白背景には設計全体か部品に white_threshold（例 245）を指定すると画像端につながる白を除く。白い衣装が背景に接する場合は切り抜いた RGBA を使い、この設定を省く。
- 通常生成で audit.json を確認。部分修正は `python scripts/character_layers.py design.json NEW --before BASE --allow coat` の形で再生成し、許可外差分で停止した版は採用しない。前版の指定がないと単体検査のみ。報告には推定箇所・未検査・手順からの逸脱を含める。


採用済みの画像、版、ポーズ、縮尺、納品範囲を確定する。静止モデルだけならリグ以降は不要。既存の生成モデルやリグを修正する依頼では、元の方式と点順を維持する。ここで扱うのは部品別の断面から形を構築する方法。画像生成モデルによる初期形状が指定された場合は 旧版 old/gs-modeling-v3/SKILL.md の工程を使う。

## 三面図と部品

1. 正面の頭頂・顎・肩・腰・膝・足裏を基準に各画像の尺度、左右、床を合わせる。見えない背面や側面を補う場合は推定として記録し、正面の顔や輪郭を描き替えない。側面で腕と胴が重なる場合は別部品に分け、正面から幅、側面から奥行きを採る。
2. 装束の下に必要な支持面を用意し、内衣、外衣、袖、帯、髪、道具の順に独立した ID と所属ボーンを与える。層の表示を切り替えて確認する。外側は内側の断面に布厚と可動余裕を加え、肩・腰の固定点から裾へゆとりを増やす。袖口や前開きの空洞は閉じた断面を重ねず、角度範囲を切った表裏と縁で作る。
3. [断面データと実行例](references/workflow.md) に従い scripts/character_layers.py で静止 PLY と部品表を生成する。隠れる部分に別レイヤーの色を焼き込まない。横向きの腕、毛束、紐、長い柄は軸に沿った断面に切り替える。直線の柄は端から端まで共通の軸を使う。
4. 同じ尺度の正面・斜め・真横・背面で確認。正面の目の間隔、頭身、外形を保ち、横から額・鼻・唇・顎の順に奥行きを整える。口元や輪郭の突起は、表情パーツ、輪郭線、髪を個別に非表示にして発生源を絞る。顔の詳細手順は上記資料を参照。

## 部分修正と動作

承認済み版を保持し、変更した ID と依存するキーだけを再構築する。衣装や髪の点数が変わったら後続の範囲、ウェイト、表情の点番号、チェックサムを再生成。scripts/character_audit.py で変更前後を比較し、範囲外の差分が出たらその原因を先に直す。

リグが必要なら gs-character-rig の scripts/rig.py build に設計JSONか監査済み出力を渡す。[互換リグと関節テスト](references/workflow.md#rig) に従う。布の干渉は gs-character-rig、持ち物の軌道は gs-action-motion、透過スプライトは gs-to-sprite で該当工程だけを扱う。見た目、データ整合性、実際に動かした範囲を分けて報告する。

## Optional render materials

For gs-render --reflect, give a design part a material such as `"material":"metal"` or `"material":{"preset":"glass","roughness":0.28}`. Keep reflective accessories separate if they need independent highlights. The setting travels through parts.json into v1 without baking lighting into the PLY. See [gs-render](../gs-render/SKILL.md) for presets and overrides.
