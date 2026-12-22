---
name: gs-character-modeling
description: 人型のイラストや三面図・四面図から、正面の見た目を優先して身体・衣装・髪・装飾を部品別に積み上げる計測式3D Gaussian Splatting。少女のドレスや和装キャラのようなレイヤー制作、横顔・目・口の局所修正、互換リグの部品検査と関節テストに使う。
---

# 人型キャラクターの計測モデリング

生成時の preview.png は正面・45度・側面・背面を共通縮尺で並べたCPUガウス合成。2倍解像度で深度順に合成する。大規模モデルでは python -m pip install numba で高速化できる。


## 手順からの逸脱は禁止

原画があるときは、計測と投影の手順を必ず使う。目分量の数値、描き直した顔や髪、切った投影で代用しない。

1. 見える部品は、原画から切った masks で形を決める。奥行きは側面図から測る。
2. 色は projection か、その部品だけを切り抜いた front / back テクスチャで付ける。目・鼻・口・髪の模様を自作しない。
3. 隠れて見えない支持面だけは rows を直接書ける。部品に `"hidden":"見えない理由"` を付ける。正面か背面で見えていれば不合格になる。
4. 生成コマンドは projection のある設計を毎回検査する。違反があれば audit.json の status が failed になり、終了コードも0以外になる。その版は採用も納品もせず、分割や着せ替えにも進まない。
5. 手順ではできないと確かめたときだけ、できない理由・試したこと・代案をユーザーに示して承認を待つ。承認前に進めない。承認後は設計に `"deviations":[{"rule":"違反名","why":"理由","approved":"承認の言葉そのまま"}]` を書く。承認の言葉を推測で書かない。
6. やり直しを指示されたら、失敗した版の設計や出力を流用せず、原画から測り直す。

| 違反名 | 意味 |
| --- | --- |
| rows:部品 | 見える部品の断面を手で書いた |
| paint:部品 | 正面で1%以上見える部品の投影を切った |
| hidden:部品 | 隠れているはずの部品が見えている |
| front:番号 | 正面を上から12段に分けた1段が、原画と輪郭か色で合わない |

検査は正面の一致と手順だけを見る。側面、斜め、顔の印象は、原画と同じ大きさに並べて自分で確認する。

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

## 着せ替え

素体・衣装・小物を別々に作る依頼、2着目の追加、混ぜ着は gs-character-rig の scripts/wardrobe.py を使う。手順は同スキルの references/wardrobe.md。

## 部分修正と動作

承認済み版を保持し、変更した ID と依存するキーだけを再構築する。衣装や髪の点数が変わったら後続の範囲、ウェイト、表情の点番号、チェックサムを再生成。scripts/character_audit.py で変更前後を比較し、範囲外の差分が出たらその原因を先に直す。

リグが必要なら gs-character-rig の scripts/rig.py build に設計JSONか監査済み出力を渡す。[互換リグと関節テスト](references/workflow.md#rig) に従う。布の干渉は gs-character-rig、持ち物の軌道は gs-action-motion、透過スプライトは gs-to-sprite で該当工程だけを扱う。見た目、データ整合性、実際に動かした範囲を分けて報告する。

## Optional render materials

For gs-render --reflect, give a design part a material such as `"material":"metal"` or `"material":{"preset":"glass","roughness":0.28}`. Keep reflective accessories separate if they need independent highlights. The setting travels through parts.json into v1 without baking lighting into the PLY. See [gs-render](../gs-render/SKILL.md) for presets and overrides.

## 質感の指定

依頼の言葉をそのまま look に置き換える。「宝石のキャラ」はトップレベルに `"look":"gem"`、「バックルだけ金属」はその部品に `"look":"metal"`。look は生成時の質感と gs-render の反射材質をまとめて設定する。何も書かなければ指定した色か原画の塗りのまま。

| 依頼 | look |
| --- | --- |
| アニメ調、シンプルな色 | anime（単色に2段の影） |
| 宝石、クリスタル、ガラス細工 | gem |
| 金、銀、鉄、メッキ | metal |
| 編みぐるみ | yarn |
| 布、革、水、目 | cloth、leather、water、eye（反射材質だけ設定） |
| 加工しない | plain |

```json
{
  "look":"anime",
  "looks":{
    "ruby":{"base":"gem","color":"c01838"},
    "gold":{"base":"metal","color":"e0b050"},
    "scale":{"surface":{"type":"texture","tint":"tiles/scale-tint.png","height":"tiles/scale-height.png","size":[14,14],"relief":0.1},"material":"cloth"}
  },
  "parts":[{"id":"crown","look":"gold"},{"id":"tail","look":"scale"}]
}
```

- 全体の look は、部品に look か surface があればそちらを優先する。貼り付ける目（decal）には掛からない。立体の目・鼻・口は `"look":"eye"` か `"plain"` を付ける。color を持つ look は部品の色、裏地、縁、端面も置き換える。
- 原画に影がある場合は anime を重ねない。原画の塗りをそのまま使うなら look を書かない。
- gem の面は身長の約6%を目安に自動で決まる。変えるなら `"surface":{"type":"gem","cuts":82}`（16〜512、小さいほど面が大きい）。青寄りの氷の色は `"cool":1`。metal は `"surface":{"type":"metal","polish":0.8}`（0はつや消し、1は鏡面）。yarn は `"surface":{"type":"yarn","pitch":12,"relief":0.105,"fuzz":0.18}` で、step は pitch の1/7以下。陰影は焼き込みで、屈折と視点で動く光は再現しない。動く光は gs-render の --reflect を使う。

### ない質感は作る

一覧にない質感（鱗、縄編み、木目、レザー、和柄など）は、繰り返せるタイルを作って貼る。専用の処理をコードに足さない。リポジトリでは shared/、単体導入ではスキル内の shared/ を使う。

```sh
python -B shared/textures.py draw shared/texture_recipes.json WORK/tiles/scale --name scales
python -B shared/textures.py draw WORK/my_recipe.json WORK/tiles/pattern
python -B shared/textures.py crop original.png 120 80 184 144 WORK/tiles/fabric
```

1. 原画に無地に近い見本の範囲があれば crop、なければ 見本レシピ（shared/texture_recipes.json） を複製して式を変える。height は凹凸、tint は部品色に掛ける明暗（明るい所が部品色になる）、color は色そのもの（3式）。どれも x（右）と y（下）の 0〜1 の式で、sin cos abs sqrt exp floor min max clip where hypot noise(x,y,個数,種) cells(x,y,個数,種) を使える。用意済みのタイル画像を指定してもよい。
2. OUT-repeat.png を開き、継ぎ目と模様の向きを見る。端がつながらない式はエラーになる。
3. surface の texture に指定する。画像は設計JSON基準。size は1枚の幅と高さ（設計座標）で step の6倍以上。relief は凹凸（0〜0.3）。模様の中の細い線は step の3倍以上の幅にする。横向きの筒では長さ方向が y になる。
4. 正面・斜め・背面で、模様の大きさと潰れを確認する。潰れたら size を広げるか step を小さくする。

## テーマの切り替え

設計JSONからのビルド時に `--theme theme.json` を付けて新しい出力先を使う。元の設計は変更しない。次の例では body に独自の材質を使い、指定色を置換する。実際の部品IDに合わせる。

```json
{
  "materials": {
    "ice": {
      "surface": {"type":"gem","cuts":96,"cool":1},
      "material": {"preset":"glass","roughness":0.18},
      "color":"78ceef"
    }
  },
  "parts": {"body":"ice","eye*":{"surface":"plain","material":"eye"}},
  "palette": {"ffaabb":"ffddcc"}
}
```

- 材質を共有するには materials の中身を別ファイルに保存し、テーマに `"library":"library.json"` を書く。場所はテーマ基準。テーマ内の同名定義が優先される。
- parts は部品IDを大文字小文字区別で照合。* や ? を使える。記載順に後から指定した属性を優先する。`{"use":"ice","color":"ffbb77"}` で一部だけ上書きできる。未登録名や一致しない指定はエラー。形や骨格の上書きは不可。
- palette は最後に単色の color とマスコットの paint の色を置き換える。投影画像の画素は変換しない。surface は生成時、material は gs-render の --reflect で使用。static.ply は parts.json と一緒に保管する。テーマにも look と looks を書ける。
