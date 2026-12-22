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

## 生成時の素材指定

設計JSONのトップレベルに `"surface":"yarn"` を書くと編みぐるみ風になる。部品の surface は全体設定を置き換える。ボタンの目、鼻、金具などは `"surface":"plain"` で滑らかに残す。未指定の既存設計は plain。描画時の反射を指定する material とは独立している。

- 宝石は `"surface":{"type":"gem","cuts":82}`。cuts はカットの基準となる頂点数（16〜512）。小さいほど面が大きい。色味は指定色のまま明暗だけを付ける。氷のような青寄りの色にするときは `"cool":1`（0〜1、既定0）を加える。色と稜線を焼き込み、楕円体は三角形の面に沿って点を移動する。断面形状は各段の半径に凹凸を付ける。目や口には plain を指定し、回転時の光沢には gs-render の glass 材質を併用する。屈折は再現しない。
- 毛糸の例は `"surface":{"type":"yarn","pitch":12,"relief":0.105,"fuzz":0.18}`。pitch は設計座標での一目の幅。省略すると全体の step の12倍。各部品の step は pitch の1/7以下にし、細部には1/12以下を推奨する。relief は凹凸の強さ（0〜0.3）、fuzz は毛羽立ち風の位置と明度のばらつき（0〜1）。糸の曲面を点の移動と色で近似し、点数を維持する。
- 原画の塗りは `"surface":"anime"` でそのまま使う。単色から作る場合は `"surface":{"type":"anime","shade":0.85}` で段階的な影を焼き込む。shade は0〜1、標準は0。光源は正面左上に固定。陰影のある原画には二重に影を付けない。
- 正面、斜め、背面を同じ倍率で確認する。目や口が埋まれば凹凸を弱めるか表情部品を少し前に出す。編み目が潰れたら pitch を広げるか step を小さくする。

断面と楕円体に対応。features は素材加工しない。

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
- palette は最後に単色の color とマスコットの paint の色を置き換える。投影画像の画素は変換しない。surface は生成時、material は gs-render の --reflect で使用。static.ply は parts.json と一緒に保管する。人物の特殊形状に gem や yarn を直接指定せず、断面部品を選ぶ。
