---
name: gs-outfit-modeling
description: 既存の wardrobe 対応キャラクターに衣装画から服を新作・着せ替えする。素体採寸、パネル、袖、プリーツ、フリル、縁取り、素材、装飾、参照マスク照合を CPU で直接 3D Gaussian Splatting に変換する。メッシュ不要。
---

# 衣装を直接スプラットで仕立てる

入力は gs-character-modeling の static フォルダ（static.ply、parts.json、必要なら face_keys.npz）、衣装画、着用先。Python、NumPy、SciPy、Pillow を使う。パスはスキル直下基準。元モデルを上書きしない。

## 設定画から新作する時の入口

新規衣装は [画像計測](references/measurement.md) を先に行い、次の一式手順と合わせて finish.py から実行する。画像領域と適用部品を drawing と trace で結ぶ。原画の見える輪郭・配色は画像から、身体に接する奥行きは着用先の素体から取得する。見えない自由端や小物の推定は分ける。既存設計は指定なしで従来どおり生成可能。

## 衣装一式の制作と仕上がり検証（通常の入口）

一式の制作・手順の検証では [仕上げ手順](references/whole-look.md) を最初に読む。設定画と素体を確認し、作る前に比較項目を決める。着用状態の全身と指定部位の設定画対比を出し、実際に見て項目ごとに判断するところまでが一工程。部分試作だけで服全体の完成を報告しない。既存の採用箇所は維持する。部分のみの依頼は指定範囲を優先する。

```sh
python scripts/finish.py BODY checklist.json design.json NEW_OUTPUT
```

## 初めての衣装を設定画から仕立てる

完成済み衣装を必要としない。採用例から移すのは寸法の決め方。quality_fit.py BODY BRIEF OUT で [ベル袖の例](examples/drafted-sleeves.json) を実行できる。素体と既存ガウスの名前の衝突を先に確認する。

1. 設定画の各部位を付け根、自由に広がる布、下から出る段、取り付け物、平面柄に分ける。前・横の対応位置を揃える。隠れた縫い代と見えている幅は別に記録する。入力は人が読んだ画像座標。完成品の比率を他キャラに固定しない。
2. guides の各ガイドに anchors（胴 top/chest/waist/knee/ankle または肢 start/end の画像上の軸位置を2点以上）、seam（胴は waist、肢は start 等）、span（取付位置の素体幅）を置く。肢は長軸に沿う向きに測る。左右差がある時は独立IDとガイドを使う。pair は左の寸法を共有する。
3. パネルごとに draft.guide、bands の [軸位置,左端,右端,任意の奥行き] を入力。奥行きがあればガイドにも depth を書く。無ければ depth_ratio または素体の縦横比で仮定。中心はホスト軸。左右非対称や開口は別パネルで扱う。腰幅に全幅を比例させると細身の体型で腿が露出する。freedom=0 は幅比例、1 は基準幅を超えた広がりを丈の倍率で移す。中間値で混ぜる。腿・脇の実際の余白は断面でも確認する。
4. ひだのある布は draft.repeat に visible（見える山数）、fraction（観察した周長の割合、既定0.5）、relief（半径の山谷差）、swing（裾の上下差）を指定。距離は画像単位。付け根で振幅をゼロにし、裾に向けて増やす。陰影も同じ位相から作る。ひだだけでは寸法の不一致を直せない。
5. 全周の段が重なる場合、下の布に sewn_under で上の布のIDを指定。上段の谷と下段の山、波打つ端の余裕を見込み、重なる範囲だけ狭める。外側から順に解く。全周 flare 同士で clear、arc、従来の folds との併用不可。袖口など飾りを見せたい部分は、端の位置と露出丈を確認し、外に重ねる意匠には使わない。stacks の全面補正を重ねない。
6. draft.strip の image と rect（貼付先の正規化UV矩形）で bands に沿って生地の局所色を拾う。柄のない面には不要。ポシェットやリボンが写り込む場合は生地のみの資料を使い、別部品で取り付ける。取り付け幅は親の局所幅、垂れは次の留め位置までの距離に対して測る。
7. 同じ素体、倍率、投影で幅比例→ひだ追加→広がり調整→縫い合わせを比較する。輪郭と別に、段が何段見えるか、縁やステッチの連続、留め具の露出、側面の厚みを確認。数値や別の衣装での成功のみで採用しない。

## 採用済みの衣装を部分修正する場合

まず [細部復元の手順](references/detail-pass.md) を読む。途中版で顔や布が良かった場合、まずその版の PLY、parts.json、参照画像、当時の設計と補正記録を特定する。直近の再生成結果で置き換えない。既に良い布は投影色・糸・ひだ・裏面を含めて保持する。全面の再採寸や stacks は初期状態で使わない。

1. 採用済み着衣モデルを BODY にする。素体の原版と衣装が別の場合は BODY に原版を指定し、approved_source の donor と partition で preserve_base の着衣合成を実行。donor は補完済みの静的モデル、partition は detach / supplement / wear 等の合成指定。ポーズと座標系を一致させる。必要な手や身体の補完は先に済ませる。
2. 保持する服の寸法を直す場合だけ approved_source.pattern に refit.py の設計ファイル（step、warp、sections 等）を指定。既に補正済みの donor に二重適用しない。ポシェットと各フリル段の stations を分け、留め位置・幅・奥行き・高さを局所調整。pattern 単独でも使用可能。各パスは設計JSON基準。
3. quality_fit.py BODY BRIEF OUT を実行。通常の設計JSONに次のようなキーを追加する。既に着衣済みなら approved_source 全体を省略できる。

```json
{
  "approved_source": {"donor":"prepared","partition":"partition.json"},
  "replace_only":["belt","buckle"]
}
```

parts と inventory は作り直す部品だけ。replace_only は左右展開後の実名を指定。親を作り直すときは影響する縁取り・留め具も列挙する。keep、keep_bones、refit_keep とは併用しない。対象外を保持し、部品名の欠落や意図しない追加はエラー。既存の骨・表情・動作は別に確認する。
4. 原版の再現では PLY と部品情報を照合。新規変更時には対象外の一致と四方向の見た目を確認する。輪郭一致度だけで細部を失った候補を選ばない。

## 制作順

衣装画の細部を再現するとき、または新版で旧版の特徴が消えたときは、部品一覧の作成前と試着後に [ディテール復元手順](references/detail-pass.md) を使う。

1. 元の静止画と衣装画を同時に見る。正面優先。正面・横・背面・詳細のどこから読んだか、欠けた視点の推定、残す頭飾り・髪・靴を記録。衣装の境界と重なり順を決める。顔や手足の作り直しはしない。
2. `python scripts/outfit.py BODY` で採寸。腰周り・首幅・肩幅、四肢の軸・長さと太さを確認。旧式の素体でアンカーがなければ gs-character-modeling で本体と衣装を分ける。既存衣装に合わせて体形を変えない。
3. 作り始める前に inventory を衣装画から独立して作る。片側だけの装飾、裏地、縫い目、ポケットのマチ、靴の甲・底・留め具・紐、細い縁も別々に識別する。部品生成後に inventory を出力で埋めてはいけない。画像領域を design 内の sources に部品名別に記録してよい。文字や色面で立体部品を代用しない。
4. [ドレス](examples/pleated.json) と [前開き](examples/coat.json) を記法の例に、対象ごとの JSON を書く。例の形を無条件に流用しない。衣装画からの解釈は視覚モデル、人間の確認、採寸・配置はスクリプト。デザインごとの Python 追加を前提にしない。
5. `python scripts/outfit.py BODY DESIGN.json NEW_STATIC`。素材の薄い縁は本体より細かく採る。顔と髪を含む base は維持。前衣装の非表示点は中立状態のハッシュを照合できた場合だけ復元する。keep、keep_bones で指定しない旧衣装は外れる。取り付け先を先に列挙する。
6. measurements.json、review.json、比較画像を確認。gs-render で同じ倍率の正面・45度・真横・背面と部位拡大を作り、入力と照合する。サイズ、縫い目、開き、色、素材、厚さと部品の欠落を調べる。違いは原因の部品の設計値を直し、新しい出力先で再実行する。未対応の構造は省略して合格扱いしない。
7. 静止状態を確認後に gs-character-rig の `python scripts/rig.py build NEW_STATIC NEW_RIG` を実行する。表情、腕下ろし、肘・膝曲げ、歩行時のめり込みを目視確認する。静的な clear は布シミュレーションや関節テストの代わりにならない。

## 設計 JSON

- name、inventory（必須部品 ID の配列）、materials、parts が必須。keep は旧部品名、keep_bones は残す骨名。spacing は腰幅に対する採点間隔。既定 0.013。CPU の gs-render 用は等方ガウス。anisotropic:true は法線方向を薄くし、対応する外部レンダラー向け。全点に回転を保存。
- 各部品の id は識別子。pair:true で host と id に _L と _R を付ける。material は材料名。density_step は相対間隔。bone は省略時にホストの骨を継承。physics は gs-character-rig のプロファイル名。素体側の physics:false は優先する。
- パネルは host を chest、neck、upper_arm、forearm、shin、foot などのアンカー名にする。profile は昇順の [軸位置,幅倍率,奥行倍率]。chest は胴上端0、腰1、手足は関節始点0、次の関節1。足部などは上端0、下端1。fit は follow（実断面）、flare（腰幅基準）、rigid（全体の外接寸法）。ease は片側に足す腰幅比。rigid は形状基準であり、硬質素材の可動確認は別途必要。
- arc は正面0度、背面180度の開始・終了角。holes は [u,v,半径u,半径v] の楕円開口の配列。u は arc に沿う0〜1、v は軸方向の0〜1。folds は [周回あたり山数,半径倍率の振幅,腰幅比の波高]。twist は縦に進む位相差（ラジアン）。布の層はそれぞれ別パネルにする。
- clear は包み込む対象のアンカー名または先に生成した部品 ID の配列。例 ["chest","thigh_L","thigh_R"]。clearance は余裕の腰幅比。軸方向の重複範囲で谷側の楕円断面を拡げる。開口・波打つ端の局所接触、別パーツ間の干渉は目視も必要。after が残れば要修正。
- 縁取り・紐は先行パネルの id を host にし、path に [u,v,面からの持ち上げ量] を並べる。radius は幅方向の半径、height は厚み方向の半径。いずれも腰幅比。印刷だけの模様は print に {"image":"label.png","rect":[0.4,0.3,0.6,0.5]} を指定できる。設計ファイル相対の RGBA。独立した立体装飾にはパネルや曲線を使う。
- materials の各項目は color（6桁RGB）、kind（plain、denim、knit、cotton、leather、rubber、metal、lace）、pitch（柄の腰幅比）、opacity（0〜1の開区間）。色と局所凹凸・透過を生成する。反射の明暗は固定で、視線依存の反射は別工程。

## 前開きの幅が変わる服と細長い模様

高さごとに開口幅を読む。パネルの arc_rows は [縦位置v,開始角,終了角] の配列。v はパネル上端0から下端1までの昇順。角度は正面0度。例では襟側と裾側が広く開き、腰で狭まる。左右の端は path の u=0 と u=1 で縁取る。裏地は同じ開口の内側に独立配置する。

```json
{"arc_rows":[[0,40,320],[0.4,20,340],[1,34,326]],"strips":[{"image":"design.png","rect":[0,0.45,0.15,1],"rows":[[0,120,138,180],[0.5,106,146,240],[1,80,145,320]],"strength":0.95,"feather":0.04}]}
```

strips は写真や原画から直接ガウスの色を採る。rect は貼り先 [u0,v0,u1,v1]。rows は [貼り先内の縦位置0〜1,原画左X,原画右X,原画Y] を順に記録する。原画の模様の両端を数か所測り、背景、袖、手、留め具を避ける。左右Xを逆にすると鏡映。strength は色の混合率、feather は左右端をなじませる幅の比率。隠れた布を反転流用した場合は推定と明記する。柄の色だけを採る機能なので金具や刺繍の盛り上がりには別の造形が必要。

## 照合

references は例として [{"parts":["skirt"],"view":"front","mask":"front.png","box":[300,600,724,1000],"min_iou":0.9}]。必ず対象の孤立した輪郭を黒地白のマスクで渡す。box はその画像全体の設計座標 [左X,上Y,右X,下Y]、side では X を奥行 Z に読み替える。身体ランドマークで倍率と位置を登録してから比較する。任意に輪郭を引き伸ばして合わせない。

赤は参照のみ、水色は生成のみ、白は一致。幅・高さの誤差5%、中心ずれ3%、画像外点なし、IoU既定0.9。全点投影なので裏側や隠れた装飾を混ぜない。correction_required は修正対象、visual_review_required は目視待ち。unmeasured の部品、画像がない視点や材質、動作は未評価として区別する。出力成功だけでデザイン一致とは判定しない。

## 実験版の採寸と再仕立て

通常の outfit.py は引き続き使える。輪郭から断面を起こす場合にだけ次を使う。リポジトリ直下で実行する。

```sh
python skills/gs-outfit-modeling/scripts/quality_fit.py BODY skills/gs-outfit-modeling/examples/measured.json work/quality/new
```

1. 素体の採用版を固定し、衣装資料から部品、左右差、開口、縁、柄、光沢を inventory に先に列挙。簡略版の合格で代用しない。顔・髪・表情は keep / keep_bones を確認。
2. 胴を中心とする各層を内から順に記載。正面・側面・背面を同じ姿勢で切り分け、各 views に白地物体・黒背景の mask、透明なら alpha=true、単色背景の資料なら background=[R,G,B] と threshold、または size と polygon を指定。重なりや背景の誤抽出を目視し、隠れた箇所の補完を記録する。画像の意味分解は自動化していない。
3. 各画像で anchors に top（胴上端）、chest、waist、knee、ankle のうち2点以上のピクセルYを記載。画面外も可。span は元の素体腰幅（側面では腰の奥行き）、center は中心X。正面が幅、側面が奥行き、背面は照合用。背面は左右を揃えておく。側面省略時の depth_ratio は素体比が既定。curved_hem で弧形判定を上書きできる。左右非対称、袖、ジャボ、装具は通常の profile、pair、arc_rows、path、strips で別部品として設計する。
4. over は内側の衝突対象名。脚や既存パネルも必要に応じて加える。gather は高さ0〜1に対するひだ強度0〜1の列。trims は at で高さを指定する縁。materials の sample に image と mask を指定すると領域中央値を採色する。描画様式は素体に合わせて kind と柄を選ぶ。
5. bands.json、design-N.json、candidate-N/review.json と compare-*.png を照合。赤が資料のみ、水色が生成のみ。寸法5%、中心位置3%、IoU 0.90以上、画面外ゼロ、帯幅5%、弧形裾の高さ差95パーセンタイル3%、指定干渉ゼロを目安にする。deviations.json の帯は目標幅÷実幅−1。穴・装飾や裾の折り返しは投影だけで判定できない。
6. 自動補正する場合は初回から --response 回答ID --rounds 3 を追加。回答内の全工程で同じIDと同じ --db（既定 work/quality/cycles.sqlite）を共有。手修正も先に python quality_cycles.py 回答ID バッチID で予約する。初回生成を除き合計3回まで。干渉数、最大誤差、誤差総和の順で改善しなければ停止。result.json の selected を選び、旧版と同尺度の四方向で顔・髪・袖・腰・靴・柄を確認する。未測定と未解決を報告し、採用版を上書きしない。
7. --rig は数値検査通過後に隣接する gs-character-rig の build を呼ぶ。stress.json と動作時の貫通を別に確認。自動検査は着用状態の見栄えや動的な干渉まで保証しない。

## 実験版の積層仕立て

[設計例](examples/stacked.json) を通常の outfit.py または quality_fit.py に渡す。stacks を省けば従来どおり。素体を保存し、着脱時は元の素体と設計から作り直す。

- parts で布と縁取りを生成後、PLY 保存前に stacks の各 layers を内から順に処理する。各段は部品IDまたは同時に被せるID配列。裏地と表地、左右のラペルは同じ段に置く。path の縁取りは親に追従するので列挙しない。
- host は断面の軸、body は保護する素体アンカー。胴のコートなら chest と左右の thigh、必要なら shin も列挙。under は別軸で仕立て済みのズボンなど、内側で圧縮・遮蔽してよい部品。複数の積層に同じ部品を登録しない。左右の袖は別軸・独立IDで扱う。
- 例は材料ごとに thickness（腰幅比）、compressibility（圧縮性）、stiffness（硬さ）、drape（柔らかな追従）、occlusion を指定できる。後三つの数値は0〜1。既定は kind から推定。occlusion が never の外布、lace、opacity が0.95未満の布は下層を隠さない。開口は角度・高さの格子で推定。小穴や重なりの境界は必ず拡大確認する。
- 下層の余裕を圧縮し、外布は max_expand（既定腰幅の0.12）まで広げる。素体に必要な最低幅を優先。隠れる下層の衝突点は削除せず不透明度を落とす。anisotropic 有効時のみ法線方向の厚みも縮小する。既存の等方専用プレビューには既定設定を使う。
- stack.json で各段の compressed、hidden、max_lift、limited_cells（広がり制限に達した領域）、body_override（素体を優先した領域）を確認。これらは干渉の確定数ではない。従来の clearance は積層前の測定。前開き・横・背面と装飾を比較し、過剰な圧縮や露出を確認する。静止画用の処理で、ポーズ変更時の再計算は含まない。
