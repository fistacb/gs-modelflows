---
name: gs-outfit-modeling
description: 既存の wardrobe 対応キャラクターに衣装画から服を新作・着せ替えする。素体採寸、パネル、袖、プリーツ、フリル、縁取り、素材、装飾、参照マスク照合を CPU で直接 3D Gaussian Splatting に変換する。メッシュ不要。
---

# 衣装を直接スプラットで仕立てる

入力は gs-character-modeling の static フォルダ（static.ply、parts.json、必要なら face_keys.npz）、衣装画、着用先。Python、NumPy、SciPy、Pillow を使う。パスはスキル直下基準。元モデルを上書きしない。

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
