# 質感とテーマ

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

## Optional render materials

For gs-render --reflect, give a design part a material such as `"material":"metal"` or `"material":{"preset":"glass","roughness":0.28}`. Keep reflective accessories separate if they need independent highlights. The setting travels through parts.json into v1 without baking lighting into the PLY. A metal look paints soft reflection bands as a fallback and stores what gs-render needs to replace them with moving reflections, so do not add highlights by hand. See [gs-render](../../gs-render/SKILL.md) for presets and overrides.
