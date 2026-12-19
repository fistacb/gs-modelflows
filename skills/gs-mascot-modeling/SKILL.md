---
name: gs-mascot-modeling
description: マスコット、ゆるキャラ、デフォルメ動物の正面画・三面図から、計測した設計JSONで3D Gaussian Splatを生成・部分修正する。表情、階層ボーン、PLY、Blender連携、スプライトスタッキング、GIF、光源用法線・深度の再利用可能な処理。Momo方式やサメと同じ作り方の依頼にも使う。既存の別形式のリグや複雑な人型をこの形式に無断変換しない。
---

# GS マスコット制作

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
