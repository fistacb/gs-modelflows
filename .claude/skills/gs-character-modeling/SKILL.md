---
name: gs-character-modeling
description: 人型のイラストや三面図・四面図から、正面の見た目を優先して身体・衣装・髪・装飾を部品別に積み上げる計測式3D Gaussian Splatting。少女のドレスや和装キャラのようなレイヤー制作、横顔・目・口の局所修正、互換リグの部品検査と関節テストに使う。
---

# 人型キャラクターの計測モデリング

生成時の preview.png は正面・45度・側面・背面を共通縮尺で並べたCPUガウス合成。2倍解像度で深度順に合成する。大規模モデルでは python -m pip install numba で高速化できる。


## 新規の全身キャラは原画の完成形を先に作る

標準は従来の部品別モデリング。原画の衣装・手・髪・固有装飾を含む全身を、下記の「形と投影方式を選ぶ」から制作する。通常は wardrobe、--base-only、着せ替え用の再構築を行わない。部品マスクと複数方向の投影で形・色・明暗を拾い、前髪、手指、重なる薄布や揺れ物まで照合する。素材や色の簡略化を前提にしない。

着せ替えが必要なときだけ以下の工程を使う。原画から見えている身体や手足は衣装と同じ密度・陰影で仕上げる。隠れていた推定部位が衣装変更で露出する場合は、補完用の大まかな形のまま採用せず、手指の分かれ、手首のつながり、膝と足首の輪郭を拡大確認する。

## 既存の完成版を着せ替え用に分ける

原画と初期完成版を基準にする。着せ替え後の直前版だけを基準にしない。承認済みの static.ply と parts.json を一緒に保管する。リグしか残っていない場合は対応する静的出力を探し、master.ply と点の並びまで照合する。

1. 原版の全部品を確認する。取り外す旧衣装の ID だけを detach に明記する。髪、目、口、キャラ固有の帽子・触手・尾・薄布は役割と原画を見て判断し、原則として残す。layer や骨名だけから衣装を一括削除しない。
2. 同じ座標系、姿勢、肩・首位置で、隠れていた身体の補完用 static を用意する。wardrobe.base 内の必要な部品 ID を supplement に列挙する。存在する顔や髪は再生成しない。骨格は補完版から継承するので、原版と関節位置を突き合わせる。服の下しか見えない部位の寸法と材質は推定と記録する。
3. 補完版の wardrobe.anchors を引き継ぐ。元部品名を優先するときは anchors に対応を指定する。wear は今回残す補完版の服だけにする。指定例の部品名は実データに置き換える。

```json
{"detach":["old_coat"],"supplement":["torso"],"anchors":{"chest":"torso"},"wear":["jacket"]}
```

```sh
python scripts/preserve_base.py MASTER_STATIC DONOR_STATIC plan.json NEW_BASE
python scripts/preserve_base.py MASTER_STATIC DONOR_STATIC plan.json NEW_DRESSED --dressed
```

4. partition.json で元の部品一覧と比較。データ検査と見た目の検査は別に行う。原版・分離版・試着版を正面、斜め、横、背面で同じ尺度にし、髪の流れ、顔の色、目口、装飾の数、手首、膝と足先を確認する。rig.py build 後に表情と関節を検証する。
5. 原版自体の髪に服の柄が投影されている場合だけ、無補正版を保存してから color_repair に対象を明示できる。同名・同じ点順・同じ位置の補完版の色を、指定範囲に限って転写する。bounds は設計座標の [最小XYZ,最大XYZ,境界のぼかし幅]。例 `{"color_repair":{"hair_back":{"bounds":[[300,490,-300],[750,810,0],68]}}}`。補正した部品を原版と完全一致とは扱わない。

新しい体格に転用する機能ではない。座標や表情対象が不一致、物理グループが分割される、素体の関節が成立しない場合は、入力側の区分や補完形状を直す。旧版の着色を保つために旧衣装を素体の中に残さない。

## 着せ替え用の補完モデルを設計する場合

1. キャラの設計JSONには、衣装が隠している部分まで連続した素体、首、顔、髪、表情、常設部品だけを置く。服の下は無地のフィットしたインナーで補い、隠れた形は推定と記録する。袖を腕に、靴を足に、スカートを腰や脚に流用しない。肩と股関節で部品が重なることを確認する。
2. 初期衣装も別のJSONにする。襟、袖口、裾、手袋、靴、着脱する装飾とそれらの画像・マスクは衣装側に置く。元絵の服の柄を素体へ投影しない。画像に服が残る場合は部位ごとの透過マスクを使い、隠れる身体には paint.views を空配列にして無地を指定する。衣装の投影は衣装部品の front/back を使う。
3. [素体例](examples/wardrobe/design.json)の wardrobe と同じ方式で[初期衣装](examples/wardrobe/dress.json)と[別衣装](examples/wardrobe/jacket.json)を登録する。例の数値や体格は原画に合わせて作り直す。着せ替え依頼では既存の素体を再利用し、衣装画を照合して服のJSONを追加する。服の下の形がない旧作は独立した身体を補ってから移行する。旧設計の部分修正や全身でない依頼は従来形式で扱える。

```json
{"wardrobe":{"anchors":{"chest":"torso","head":"face","neck":"neck"},
 "default":"dress","outfits":{"dress":"dress.json","jacket":"jacket.json"}}}
```

- anchors は骨名から常設部品IDへの対応。chest、head、neck と左右の upper_arm、forearm、hand、thigh、shin、foot（_L と _R）が必要。各骨で layer が body の部品が1つなら自動選択する。衣装側の fit.host、host、neck は `@chest`、`@neck`、`@upper_arm_L` のように参照できる。fit は profile に使い、水平な腕などは形に合った部品を別途設計する。
- 服は毎回、素体に1セットだけ追加する。remove は使わない。カタログのパスは設計JSON基準。--outfit には登録名か外部JSONのパスを指定する。指定なしなら default、default なしなら素体。身体や顔を変えないテーマは衣装IDだけに適用する。
- 素体と初期衣装を同じ尺度で確認し、着替えたときの欠損、隠れた元の服の色、襟や手首の切れ目を確認する。以下はスキル直下で動く検証例。別衣装の生成は依頼がある場合に行う。

```sh
python scripts/character_layers.py examples/wardrobe/design.json work/base --base-only
python scripts/character_layers.py examples/wardrobe/design.json work/dress
python scripts/character_layers.py examples/wardrobe/design.json work/jacket --outfit jacket
```

audit.json の wardrobe.base_sha256 は服の下の非表示だけを戻した素体の点群を比較する値。衣装のみの変更で不一致なら顔・身体の形状や色への混入を調べる。設計JSON、素材、衣装JSONを一緒に保存する。出力PLYだけでは新しい衣装を取り付けられない。

## 衣装を決める前の体型検査

wardrobe 指定の補完モデルは --base-only で作り、audit.json の proportions を確認する。preserve_base.py からの出力は partition.json とリグ後の体型検査を使う。リグ後は report.json の proportions を優先する。設計時の関節は明示した head または断面上端の中心からの推定で、リグ後は実際の関節。直立姿勢で使う。

- 設計JSON直下の proportions に原画で確認できた crown（帽子を除いた頭頂Y）、chin（顎Y）、crotch（股下の始点Y）を任意指定できる。未指定なら頭の部品の上下端と胴の下端を使う。estimated に出る代用値は髪や腰の別部品があるとずれる。衣装に隠れている場合は推定と明記し、調整対象を固定値で上書きしない。
- heads は頭身、inseam は股下から床までの長さ÷身長。shoulder_span と pelvis_span は左右の肩関節間・股関節間の距離を身長で割った値で、服や身体の外幅ではない。hip_y、knee_y、ankle_y は頭頂から下へ測った平均位置÷身長。
- 原画や採用済み素体から許容範囲を決められる場合だけ、proportions.ranges で指標ごとに [下限,上限] を指定する。review は範囲外、関節の上下逆転、股下の推定が股関節から膝の間にない場合、足底の床からのずれが身長の1%を超える場合に出る。空でも美的な合格判定ではない。
- 同じ尺度で肩と足裏を合わせ、正面・側面・片膝上げを比較する。腰が高い場合は胴の下端、股関節、上下脚の長さと膝位置を一緒に確認。骨だけを動かさない。衣装を戻して裾・靴と関節の整合も確かめる。

既存の wardrobe ビルドはリポジトリ直下で `python shared/proportions.py STATIC --rig RUN/v1 --spec landmarks.json` から再計測できる。--spec は proportions の中身だけを入れたJSON。--rig と --spec は省略可。

## 顔の奥行きを維持する

目や口が厚い塊として浮く場合は、設計JSON直下の face_fit で profile の顔に沿わせる。正面の位置と色を保ち、奥行きだけを置き換える。指定するのは同じ頭骨に付く薄い目・まぶた・口など。立体の鼻、眼球、髪は含めない。顔に目や口が描き込まれている場合は先に下地を整える。

```json
{"face_fit":{"host":"face","lifts":{"lidbase_L":0.4,"eye_L":2,"lidbase_R":0.4,"eye_R":2,"mouth":1.8}}}
```

lifts の値は設計座標の単位で顔表面から手前への距離。下地より目を少し高くする。静止時と表情の50%・100%で奥行きを検査する。limit は許容距離で既定は顔の最大幅の5%。モデルの尺度に合わせる。未設定の wardrobe では頭部の表情対象が大きく突出すると audit.json の face_review に記録する。自動で形を変えない。補正時の audit.json の face_fit は部品別の最大距離を示す。

### 調整済みの顔を保存する

リグの補正前と採用済みの v1 が両方あるときは、同じ部品ID・骨・点数・座標系であることを確認し、顔の下地を含めて保存する。両方とも master.ply とハッシュを更新した監査可能な版を使う。

```sh
python scripts/capture_face.py BEFORE/v1 APPROVED/v1 face.npz --parts face eye_L eye_R lidbase_L lidbase_R mouth lipbase
```

設計JSONの隣に face.npz を置き、lifts の代わりに `"face_fit":{"host":"face","archive":"face.npz"}` を設定する。補正前の部品ハッシュが変わると適用を停止する。顔の色や形を変更する場合は新しい版で再確認して保存し直す。衣装テーマの一括指定で顔まで変更しない。再生成時は必ず補正設定を含む設計を使い、素体分離や衣装追加で設定とファイルを落とさない。

正面・斜め・真横を同じ倍率で確認し、閉眼時の虹彩の露出、口の筋、顔の輪郭から浮く目と口を確認する。採用済み版と再生成版の顔の部品ハッシュと表情キーを照合する。全体の点順が変わった場合は部品内の点番号で比較する。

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

## 生成時の素材指定

設計JSONのトップレベルに `"surface":"yarn"` を書くと編みぐるみ風になる。部品の surface は全体設定を置き換える。ボタンの目、鼻、金具などは `"surface":"plain"` で滑らかに残す。未指定の既存設計は plain。描画時の反射を指定する material とは独立している。

- 宝石は `"surface":{"type":"gem","cuts":82}`。cuts はカットの基準となる頂点数（16〜512）。小さいほど面が大きい。色と稜線を焼き込み、楕円体は三角形の面に沿って点を移動する。断面形状は各段の半径に凹凸を付ける。目や口には plain を指定し、回転時の光沢には gs-render の glass 材質を併用する。屈折は再現しない。
- 毛糸の例は `"surface":{"type":"yarn","pitch":12,"relief":0.105,"fuzz":0.18}`。pitch は設計座標での一目の幅。省略すると全体の step の12倍。各部品の step は pitch の1/7以下にし、細部には1/12以下を推奨する。relief は凹凸の強さ（0〜0.3）、fuzz は毛羽立ち風の位置と明度のばらつき（0〜1）。糸の曲面を点の移動と色で近似し、点数を維持する。
- 原画の塗りは `"surface":"anime"` でそのまま使う。単色から作る場合は `"surface":{"type":"anime","shade":0.85}` で段階的な影を焼き込む。shade は0〜1、標準は0。光源は正面左上に固定。陰影のある原画には二重に影を付けない。
- 正面、斜め、背面を同じ倍率で確認する。目や口が埋まれば凹凸を弱めるか表情部品を少し前に出す。編み目が潰れたら pitch を広げるか step を小さくする。

profile のみ対応。全体指定でも shell、tube、torus、decal などは元の仕上げを維持する。

## テーマの切り替え

設計JSONからのビルド時に `--theme theme.json` を付けて新しい出力先を使う。元の設計は変更しない。次の例では body に独自の材質を使い、指定色を置換する。実際の部品IDに合わせる。

```json
{
  "materials": {
    "ice": {
      "surface": {"type":"gem","cuts":96},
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

## 衣装を交換する

人物の設計JSONに `--outfit dress.json` を指定する。元の設計を保存したまま新しい出力先にビルドする。衣装の組み込み後に --theme を適用する。既に生成したPLYからは交換できない。

```json
{
  "remove": [],
  "parts": [{
    "id": "vest", "color": "955080", "material": "cloth",
    "fit": {"host":"torso","hide":true,"bands":[[0.1,1.12,1.14],[0.55,1.08,1.1],[0.95,1.15,1.16]]}
  }]
}
```

1. 旧形式の設計のみ remove に旧衣装の部品IDだけを列挙。同名を再利用する場合も旧部品を指定する。古いバインド・揺れグループの該当部品・衝突対象は解除される。表情の対象は削除不可。身体が衣装と一体なら先に独立した下地を用意する。
2. fit.host は残す身体の profile ID。bands は上から順に [相対高さ,幅倍率,奥行倍率] を3段以上。0 が上端、1 が下端。範囲外では端の断面を延長する。身幅を基準にゆとりを指定し、別体格では同じ役割の host を指定する。profile と shell に対応。cut 座標・厚み・画像は元の設計単位なので必要なら調整する。固定の小物は通常部品の記法で追加できる。front/back/masks は衣装JSON基準。新しい服は既定で元絵の四面投影を受けない。
3. hide は既定 false。true なら服の内側にある host の点を低不透明度にし、点順と衝突用の位置を保持する。襟・裾の端と前開き部分は残す。静止時の判定なので、風でめくれる裾や脱衣には使わない。audit.json の outfit.hidden と側面、背面を確認する。
4. 未指定の bone は host から継承。同じ骨ならバインドも継承し、リグ生成時にウェイトを再計算する。関節をまたぐ場合は部品の binding に bones と必要なら blend を指定。physics は skirt、cape、fixed などのプロファイル名。既存の明示グループに新しい服を加えるときは明記する。rig.physics が false のとき物理は無効。--plan はリグ全体を置換するため衣装分も含める。関節テストと風のポーズで貫通や肌の露出を確認する。

`python scripts/character_layers.py design.json NEW --outfit examples/bell_dress.json`

### 襟の作成

衣装の parts に次のような専用部品を追加できる。neck と host は実際の首と胴の profile ID に合わせる。既存の身頃を覆う場合は `"over":["bodice"]` のように下の断面部品を列挙する。首の高さ範囲と最上段の肩口が重なる設計を使う。

```json
{"id":"collar","kind":"collar","host":"torso","neck":"neck","bone":"chest","style":"round","drop":0.22,"color":"fff1ce","trim":"e8ac50","gem":"39bcee","step":1.5}
```

style は round（丸襟）、stand（立ち襟）、frill（フリル）、sailor（セーラー風）。drop は胴の高さに対する比、thickness は設計座標での厚み。step は首の半径の1/12程度から試す。gem を省くと留め具なし。gem_size は首の半径に対する割合で既定0.54。襟の裏、縁と接触影は色付きの点で表現する。首と肩の断面を使った近似なので、首振りや腕上げ時に顎、髪、肩や胸飾りと重ならないか正面・斜め・背面で確認する。

## 腰から広がる衣装
閉じた胴体の下端がすぼまる場合は、examples/wardrobe/dress.json のように fit.flare に腰位置（胴体の上端0、下端1）を指定する。例として 0.55 なら、これ以降の bands の幅と奥行き倍率は高さ55%の胴断面を基準にする。中心は従来どおり身体に追従する。重ねる裾にも同じ基準を使い、各層の開始位置と丈を変える。省略時は従来の断面追従。別体格で腰の突起、裾の狭まり、接地を正面と側面で確認する。

## 三面図から素体を作り、衣装図で着せ替える
1. 正面・側面・背面を同じ尺度にそろえる。集合絵の小さい顔は正面拡大資料を優先し、推定した輪郭・目の開き・まぶた・前髪を正面、斜め、横の寄りで確認する。確認できない状態で顔を確定しない。髪の裏、靴底、手、元の服の下の関節位置を確認し、採用版の素体と表情キーを保存する。
2. 衣装資料の正面から丈、側背面から奥行きと留め位置を読む。元の顔・髪・身体・骨格は変更せず、隠れる部分は fit.hide を使う。装飾の輪郭に影響するものは独立パーツにする。
3. 素体JSON直下の例は `"outfit_surfaces":{"cloth":{"surface":{"type":"yarn","pitch":12},"step":1.2}}`。衣装パーツ側は `"fabric":"cloth"` で参照する。明示された各設定、着る側の役割別設定の順で選ぶ。金具・皮革は別の役割に分ける。画像からの材質自動推定は行わない。shell は外面だけに適用。既存の編み目を再利用する時は元の投影設定を引き継ぎ、`"tint_from":"c4583c"` に旧色の代表値、color に新色を指定する。元の陰影が強い場合は凹凸を重ねない。
4. 閉じていない裾の profile に `"pleats":{"count":16,"depth":0.05,"wave":0.04}` を指定すると、腰を固定し、半径と丈に対する割合で裾を波打たせる。断面に合わせるデカールのホストや衝突判定には元の断面が使われるため、折り目の深い部分は別途確認する。
5. 交換前後を同じカメラで並べ、顔の寄り、編み目の大きさ、襟と袖、ポーチ、裾と腿の接触を確認する。点密度だけで元の資料の細部は復元できない。スプラット密度と元のテクスチャ解像度を分けて報告する。

## 既存衣装を別体格に合わせる場合の標準手順

着せ替えでは、最初に衣装図と採用版を確認し、元の輪郭・身体寸法・着用時の干渉を別々に評価する。ポーチや色だけの修正でサイズの判定を代用しない。既存の立体衣装があるときは次を優先する。

1. 採用した正面図の同一尺度で中心線、首、ウエスト中央、裾、胸の高さ、肘、手首を記録する。側面図は首と腰の高さを合わせて奥行きを読む。衣装だけの正面幅に腕、髪、ポーチを含めない。数値は衣装ごとに一度読み取る。自動画像認識は行わない。
2. 衣装の元モデルと着る側に、それぞれ wardrobe を持つ監査済みの静的出力フォルダを用意する。着る側は --base-only でもよい。素体の軸は正面向きで、胸は縦断面、腕は左右の上腕・前腕・手を分ける。横に伸ばした腕は rig.bones に実測の head を明記する。指定がなければ各部の最上段の中心から推定する。
3. [記入例](examples/wardrobe/re_null.pattern.json)を参考に衣装図の採寸表を作る。記入例の部品名はその衣装のもの。sections は上から [高さ, 幅, 奥行き]、waist_y はベルト中央。chest_start は首から身頃に移った高さ。ease は腰幅のゆとり倍率、max_ease は胸を収めるための上限。neck_overlap は首幅に対する襟の重なり。checks と depth_checks は設計の補間に使わない別の高さで読んだ [高さ, 寸法]。tolerance は許容相対誤差。検査を通すために後から拡大しない。
4. shells に身頃・帯・各裾、belt に腰の基準パーツ、sleeves に腕軸直交方向の最大幅を指定する。attachments は小物の辞書。width は横幅、anchor は小物の境界箱内の支点割合、at は [中心からの横距離, 高さ]。mount に前面の支持パーツ、stand_off に間隔、flex_top にストラップとして曲げてよい上部の割合を入れる。keep と keep_bones は着る側に残すもの。名前の違う旧衣装を外す場合は replace に明記する。材質は元の衣装の焼き込みを引き継ぐため、画風を変える場合は元モデルの生成時に fabric を指定する。

```bash
python scripts/tailor.py SOURCE_STATIC BODY_STATIC PATTERN.json NEW_FIT
```

5. fit.json の body、checks、contact、mounts、outline.png の金線と青い投影幅を比較する。リグに進む前に preview.png の正面・斜め・横・背面で肩の隙間、袖と手の位置、ベルト、取り付け面、裾、頭飾りを確認する。数値不合格時はモデル出力を止める。補正は衣装の設計値や断面の誤りに限定し、新しい出力先で再検証する。
6. 合格した NEW_FIT を gs-character-rig の build に渡す。腕を下ろしたポーズ、片脚を上げたポーズで再検査する。素体・顔キー・骨格・素体ウェイトの一致を比較する。袖と裾は正立姿勢での放射状断面による近似。裏側の小物、体を横倒しにした動き、布同士の全面衝突は目視確認が必要。
