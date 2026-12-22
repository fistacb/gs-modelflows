---
name: gs-mascot-modeling
description: マスコット、ゆるキャラ、デフォルメ動物の正面画・三面図から、計測した設計JSONで3D Gaussian Splatを生成・部分修正する。表情、階層ボーン、PLY、Blender連携、スプライトスタッキング、GIF、光源用法線・深度の再利用可能な処理。Momo方式やサメと同じ作り方の依頼にも使う。既存の別形式のリグや複雑な人型をこの形式に無断変換しない。
---

# GS マスコット制作

## 計測からビルドまで

原画から新規に断面を作る場合は [計測手順](references/design.md) の measure を実行し、parts の対象部品に `"section_plan":"align.json"` を指定する。sections と併記しない。パスは設計ファイル基準、計画内の front と side は計画ファイル基準の計測済み rows.json。build が sections と同じ断面計算を行い、採用した断面を design.json に保存する。再計測は元の計画付き設計を編集する。

- 原画付きの新規計測では `python scripts/mascot.py build DESIGN.json NEW --require-measurements` を使い、計測を通らない手入力断面を検出する。既存設計・作例は通常の build でも再現できる。front 指定時はその外形も measurements.json に記録する。断面計測と原画の見た目の一致は別に確認する。
- 透明領域の色を自動補完する。白背景は設計に white_threshold（例 245）を指定すると端に連続する白を除去する。白い部品が背景に接するときは透過済み画像を使う。
- report.json の warnings と deviations を確認する。警告のある版を --base にする場合、pack または sprites に進める場合は原因を確認し、必要なときだけ `--warning-reason "切手の接触を今回の修正で直す"` のように実際の理由を記録する。理由は対象版の warning_decisions.jsonl に追記される。報告には未解決警告と計測の省略を明記する。


単体導入はリポジトリ直下で `python install_skills.py --target codex --only gs-mascot-modeling` を実行する。断面生成・画像サンプリング・PLY 出力に必要な shared/ も同梱される。

目的は、原画を読む判断に集中し、同じ生成・検証コードを案件ごとに書き直さないこと。AIが今回の資料を見て設計JSONを作る。ユーザーに座標表を作らせない。今回の指示・採用済み版が優先。以下のコマンドはスキル直下基準。出力は利用者の作業フォルダーの新規パス、実行は Python 3.10+。依存は python -m pip install -r requirements.txt で導入する。

## 初回の流れ

1. 入力、採用版、真正面の優先度、求める可動部と最終用途を確認する。ユーザーから見える原画とローカルの入力を照合する。原画由来の寸法・見えない部分の推定・優先した視点を設計の notes に残す。原画の各図は独立した領域として切る。
2. [設計と計測](references/design.md)を読む。まず measure で外形を取り、対応する高さ・向きを合わせる。sections で断面の初期値を作れる。正面と横が食い違う場合、特に指定がなければ正面の表情・輪郭を優先。横幅と奥行きは別々に決める。腕や耳を胴の断面に巻き込まない。
3. 新規案件では examples/bunny.json または examples/pear.json の構造を参照する。各パーツの数、色、向き、寸法、骨、表情名は今回の資料から決める。サメの値や過去のPLYを別キャラに流用しない。部分修正では下の手順に移る。
4. `python -B scripts/mascot.py build DESIGN.json RUN`。静止モデルのみでも確認用の内部リグが必要。非可動は根の骨を1本、degrees を [0,0] にする。初回の診断は [確認と出力](references/review.md) を参照し、該当する結果画像を実際に見る。
5. 依頼の範囲で納品。静止のみは RUN/model/static.ply、可動は RUN/model/preview.html と `python -B scripts/mascot.py pack RUN KIT.zip`。スプライトが必要なら `python -B scripts/mascot.py sprites RUN OUT --stack --maps --gif` の必要なフラグだけを選ぶ。クラウド保存や他形式は頼まれた場合だけ。

## 部分修正

- 採用した RUN/design.json と reference.png を起点にする。生成されたPLYや旧版HTMLを文字列置換して調整しない。対象の ID と依存する顔パーツ等を特定し、変更の必要がないものは維持する。小さい指摘ならそのまま直す。
- `python -B scripts/mascot.py build NEW.json NEXT --base RUN --change ear_R`。複数IDは空白区切り。未指定の部品の点属性・所属骨・定義、骨格、プリセット等の差分を検出する。失敗時に対象外部品を安易に許可リストへ足さない。骨の構成や挙動自体の変更は別版として通常ビルドし、差を検証する。
- 元の形状に原因がある場合、設計の該当断面と必要な表面追従を直し、依頼された派生版を同じ RUN から再生成する。旧版の法線・リグ・点番号を混ぜない。
- 旧 Momo v2 は本スキル成立前の独自リグ。examples/momo.json は再構成のテストであり採用版の完全な設計記録ではない。既存の承認済みモデルを例の出力で置き換えない。

## 検証と保守

`python -B scripts/selftest.py` は洋梨とウサギで階層、部分修正、閉眼、ZIP、スタック、色・法線・深度、GIFを確認する。元の4793.pngがある場合だけ `--momo-sheet PATH` を追加。共通機能で足りない場合は、既存の設計形式で表せない点を特定してから共通コードとテストを拡張する。案件専用コピーを増やさない。共有スキル自体の更新は依頼範囲に従う。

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
