---
name: gs-character-rig
description: 人型3DGSの設計JSONまたは監査済み静的モデルからv1骨格、スキンウェイト、表情キー、関節テスト、衣装や髪の物理設定を生成する。既存v1への揺れ、接触、風の設定とベイクにも使う。
---

# GS Character Rig

生成時の preview.png は正面・45度・側面・背面を共通縮尺で並べたCPUガウス合成。2倍解像度で深度順に合成する。大規模モデルでは python -m pip install numba で高速化できる。 pose は出力PLYと同名のPNGも保存する。物理操作用HTMLは簡易表示のため、画質確認にはPNGを使う。


## 設計からリグを作る

Python 3.10+ で `python -m pip install -r requirements.txt`。以下はスキルディレクトリ基準。既存 v1 への物理追加だけなら下の物理工程へ直接進む。

```sh
python -B scripts/rig.py build design.json RUN
python -B scripts/rig.py pose RUN/v1 controls.json posed.ply
```

design.json は gs-character-modeling の設計。監査済みの static.ply と parts.json がある場合はそのフォルダを代わりに渡す。出力は新規パス。静的版の骨名・断面・点順を使い、RUN/v1 に互換リグを作る。設計に任意の rig オブジェクトを追加できる。既存版を保持して調整するときは RUN/rig_plan.json を複製し、`build STATIC NEW --plan edited.json` で rig 全体を置き換える。

- 標準名は root、pelvis、spine_lower、chest、neck、head と、upper_arm、forearm、hand、thigh、shin、foot に _L または _R を付けたもの。必要な祖先を補う。頭・胸は下から上、手足は上から下の立ち姿を想定。最初の同名骨所属部品を基準にする。横向きの腕、曲がった脚、髪や小物が先に並ぶ設計では source や head/tail を補正する。独自骨は parent を定義する。
- 部品は既定で所属骨に固定する。肩・肘・膝を覆う部品には bindings で影響を許す骨だけを列挙する。柄・金具・顔の固定部品は単一骨に保つ。複数骨のウェイトは骨線分への距離で配分する。blend はモデル単位の幅。
- 表情は分離済みの目や口に対して指定する。顔の色に焼き込まれた目や口は先に部品化する。scale は部品中心まわりの位置倍率、move は変位。いずれも Z 上、−Y 正面のモデル座標。骨の head/tail は設計座標 [画像x, 画像y, 手前への深さ]。次は rig の例。実在する部品名と寸法に合わせる。

```json
{
  "bones":{"forearm_L":{"source":"arm_lower_L","head":[140,160,0],"tail":[145,205,0]}},
  "bindings":{"sleeve_L":{"bones":["upper_arm_L","forearm_L"],"blend":0.025}},
  "expressions":{"blink":{"eye_L":{"scale":[1,1,0.08]},"eye_R":{"scale":[1,1,0.08]}},"smile":{"lip":{"move":[0,0,0.003]}}},
  "physics":{"groups":{"cloak":{"profile":"cape","parts":["cloak"]}},"colliders":["leg_L","leg_R"]}
}
```

controls.json 例は `{"rotation":{"forearm_L":[35,0,0]},"expression":{"blink":1}}`。回転はローカルXYZ度、表情は0〜1。元の点順のまま表情適用後にDQSで変形する。

RUN/report.json の inactive、RUN/stress.json の outside と p99_by_part、RUN/joints.json の試験範囲を確認する。初期角度は診断用。rig.tests に全骨を網羅する配列を指定して変更できる。各項目は `{"bone":"head","axis":"Z","angles":[0,-30,0,30,0]}` の形式。数値結果だけで採用せず、曲げた姿勢の隙間・突き抜けと表情を確認する。

髪・スカート・マント等の部品名を認識すると RUN/physics を自動生成する。physics.groups を明示すると指定したグループだけを処理し、false なら省略する。既存設定を維持したい場合は明示的に指定する。ベイクには Node.js を使う。

## 既存 v1 の物理設定とベイク


採用済みの v1 を保ち、部位の物性をモデルごとに一度定義する。風とタイミングはモーションごとの JSON に分離する。依頼が設定までなら設定と必要な検証で終える。プレビューや連番を求められた範囲だけ生成する。

## 入力を見極める

- v1/ の master.ply、rig_skeleton.json、skin_weights.npz を確認する。Z 上、−Y 正面、全高約 1 を想定。既存の physics.json、expressions.json、cages.json、meta.json を優先する。v1 を含む親フォルダを渡されたら実際の v1 を特定する。
- 厳密な部位指定には明示 ID を使う。骨が同じでもフードと毛先、肌と服、手と持ち物を混ぜない。身体一体の PLY しかない場合は割り当てを捏造せず、必要な部位マスクやリギング工程を明示する。既存の可動リグの作り直しは別作業。
- 未指定の物性は推定値として調整可能にする。金具は所属する革鞄等と一体化し、表布と裏地は同じ軸と固定範囲を共有する。前髪の根元、花の留め具、襟などの固定部分は動かさない。指定された部位だけの変更では他の値と所属を維持する。

## 実行

Python 3.10+、NumPy、SciPy、plyfile。ベイクは Node.js 18+、オフラインプレビューは WebGL2 を使う。既存の GS 用環境を優先する。下記パスはスキルフォルダ基準。入力、設定、出力を別パスにする。

~~~sh
python -B scripts/physics.py prepare MODEL/v1 WORK
python -B scripts/physics.py preview MODEL/v1 view.html --project WORK
python -B scripts/physics.py bake MODEL/v1 OUTPUT --project WORK --motion WORK/gust.json --time 1.6
~~~

1. prepare が生成する inventory.json、physics.json、bindings.npz、calm.json、gust.json を確認する。未割当のケージ、左右、部位点数を元データと照合する。明示プランや別の点 ID が必要なら [設定仕様](references/settings.md) に従う。次のモーションでは同じ WORK を再利用する。
2. 依頼された演出を JSON に記録する。例「マントだけになびきを付ける」は該当グループだけ simulation を有効化する。「触れてから」は無風かつ inertia=0 で接触を切り分ける。歩行生成は既存の骨格ツールで行い、同じ点順のポーズ PLY を --frames で渡す。
3. preview は静止姿勢の簡易点表示。部位別オン・オフ、風向き、強さ、突風、減衰を確認できる。保存した物性と演出は別ファイルとして維持する。既存キャラクター専用の表情・衣装・ストレステスト用ビューアはそのまま残す。
4. bake は初期状態から固定刻みで進める。基準、最大応答、収束を同じ視点・尺度で比較する。無風静止で位置不変、指定外と固定端の変位ゼロ、小物の点間距離を確認する。接触時は report.json の contacts と初動の前後を見比べる。画面のほつれや食い込みは数値だけで合格扱いしない。再現用にグループ、時刻、視点、設定を残す。

## 判定と限界

- 不一致時は ID と固定軸を先に確認し、次に可動範囲・影響量・減衰を調整する。点順やハッシュが異なる平文 PLY に古いウェイトを流用しない。
- ばねと簡易接触による演出。布同士の衝突や厳密な貫通防止、汎用物理エンジンの組み込みは含まない。特殊な形状では別軸や個別の補正が必要。外部アプリにはベイク済み PLY を渡す。
- 動作確認は python -B scripts/test_physics.py。検証に使ったモデル、推定した物性、目視できていない箇所を区別して報告する。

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

### 顔の補正を引き継ぐ

gs-character-modeling の face_fit 指定を使う。lifts は表情変形先でも顔の曲面に沿って奥行きを補う。archive は保存済みの部品別の表情変位を優先する。対象部品と表情名を rig.expressions に残す。静的ビルドを移動するときは parts.json と static.ply に加えて face_keys.npz があれば一緒に保管する。欠落や不一致では再生成し、無補正の版に戻さない。正面・斜め・横でまばたきと開口を確認する。

### 着せ替え用の素体

衣装を合わせる前に --base-only の report.json で proportions.landmarks と review を確認する。頭・胴の部品端から推定した値は原画の頭頂、顎、股下と照合する。静止画だけで決めず、同じ角度で股関節と膝を曲げてから衣装を戻す。体型に合わせて骨を移動したら素体と各衣装を再ビルドし、以前のウェイトをそのまま使わない。

設計に wardrobe がある場合は `python scripts/rig.py build design.json RUN --base-only` で素体を確認し、同じ設計から別の出力先に初期衣装（指定なし）または `--outfit jacket`（登録名または外部JSON）を生成する。衣装ごとに元の素体からウェイトと揺れを構築する。骨格の基準点は wardrobe.anchors で固定する。追加の骨は素体側の rig.bones に置き、衣装部品を骨の source や表情の対象にしない。袖や靴に対応する腕・足を残す。旧形式の remove はこの構成では使用不可。

衣装だけの変更では report.json の wardrobe.base_sha256 と v1/rig_skeleton.json、skin_weights.npz の先頭 base_points 行を比較し、首振り・腕上げ・膝曲げで接合部を確認する。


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

`python scripts/rig.py build design.json NEW --outfit dress.json --theme theme.json`

## 脚と裾の接触
衣装の閉じた profile に bone=root と physics=skirt を指定すると、Runtime.pose は thigh / shin 回転時に脚が裾の楕円断面を越える方向に布を広げる。脚の部品には thigh_L/R、shin_L/R を割り当てる。左右の腿を各32度前に上げ、斜めと横で cloth=False と既定値を比較する。関節ストレス検査は cloth=False でウェイトだけを検査する。補正は直立時の近似で、極端な姿勢、開いた布、布同士の接触、外部プレーヤーの再生は対象外。

採寸済みの衣装は gs-character-modeling/scripts/tailor.py の合格出力を build に指定する。袖の clearance は Runtime.pose で脚の補正後に処理する。cloth=False の関節試験と、布ありの腕下げ・膝上げを別々に確認する。
