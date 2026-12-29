# 原画から着せ替え可能な全身を作る

## 新規生成の実行順

1. 全身の原画を照合し、素体、衣装、付属品、顔と髪を部品ごとに識別する。各面で同じ部品を同じ ID で指定し、見える領域を measure_parts.py、毛束や紐を measure_locks.py で測る。色や対称性でまとめない。境界画像と実際の絵を照合する。
2. 測定後に intent.json で意味、対応、隠れ、支持面、順番、着脱単位を指定する。正面の左右端と位置を固定し、側面から厚みと前後位置、背面・斜めから取り付けと見えない側を補う。機械測定できない部分だけ理由を記録して推定する。設計の直接入力、別キャラクターの数値、既存全身の流用で新規測定を代替しない。
3. 素体と着脱単位を個別生成してから組み立てる。measurement.json の mode が new のときだけ新規。各 origin の measured は対応する測定入力を使ったことを示し、輪郭や見た目の正しさは別に照合する。measured+inferred は補完あり、inferred は隠れた部位。update は既存版の部分修正。existing+measured は元形状を引き継いだ箇所を含む。更新を新規生成の成功に数えない。
4. 同一出力先で全身の比較、顔の拡大、着脱を確認し、静止検査に合格してから動作検査する。問題は全体でまとめて修正し、初回後の修正は最大2回。修正時に新規・更新を切り替えない。未評価の部位や失敗を明記する。

### 顔の測定入力

正面と側面を含む測定以外に、斜め絵単体を別の strokes.json の front として測る。斜め絵で頬の遠い側の縁を cheek、側面の耳前から顎の曲がりを jaw として独立に識別する。目印領域は小さく独立に識別し、左右の並びを両画像でそろえる。頭部の face には次の形式で測定 ID のみ渡す。

    {"quarter_measurements":"quarter/parts.json","pairs":{"eyes":["eye_R","eye_L"],"brows":["brow_R","brow_L"]},"singles":{"nose":"nose"},"cheek":"cheek","turn":"jaw"}

pairs は正面と斜め両方で直接測れる組を2組以上、singles は正面・横・斜めの同じ目印を1つ以上指定する。重心と側面奥行き、頬の外縁と顎の線は測定した画素から自動取得する。参照した測定元、座標、補完理由を measurement.json で確認する。対応が取れなければ原画や識別に戻す。部位の role は eye、brow、nose、mouth。目や鼻は decal、眉は strand とし、host は顔、layer は face。顔の部品にも左右別の測定 ID を指定する。眉の中心と太さは各列に見える画素から取得する。顔の肌の測定に目や眉を含めて一つの画像で済ませない。

## 既存の造形を維持する

既存の全身設計がある場合は同じ原画で再測定し、intent.json に base_design で元の設計ファイルを指定する。wardrobe に全着脱単位と重なりを入れ、parts は測定で更新する部品だけを列挙する。元の全身設計、部品順、表情、服のひだや裾、髪の加工、手指、投影、リグを引き継ぐ。生成と修正回数は新規と同じ。

    {
      "base_design":"previous/design.json",
      "measurements":"measure/parts.json",
      "wardrobe":{"top":{"order":1,"slots":["top"],"parts":["shirt"],"covers":{"shirt":["torso"]}}},
      "parts":[{"id":"shirt","edges":true,"fit_inside":true}]
    }

edges は正面で遮られていない同じ高さの輪郭を更新する。fit_inside は covers の支持面から服の隠れた縁と丸みを決め、見えている端に収まらなければ止める。measure_color は正面の測定色を使う。毛束は lock_file と lock_group を指定し、既存の毛先の絞りを維持する場合のみ keep_taper を true にする。測定済みと既存値は measurement.json で区別する。別の原画への転用や新規作成には base_design を使わない。

## 顔の造形と部分修正

references/face.md に従う。頭蓋と顔を分け、正面の輪郭と横顔の奥行き、斜めの quarter で頬と顎を決める。顔の肌は plain、contact 0。左右の目は独立した測定 ID で layer face、host は顔、kind decal、front は対応する原画の目元、全身投影を重ねない。通常は gap を指定せず曲面に密着させる。眉と線状の口は個別測定した strand、look plain、contact 0。歯を見せた笑顔は口角と下唇を含む原画の decal で表情を残す。

顔だけの変更では元の生成環境と全身を使用する。--before と --allow で対象を限定し、顔以外の位置、色、所属を比較する。顔の正面、斜め、横顔で目尻、眉の傾き、口角、顎と生え際をデザイン画に照合する。

## 1　識別と測定

1. 原画で見分けられる素体、衣装の構成部品、装飾を列挙する。対応する左右の部品には本人基準の R・L を付ける。連続した一枚布か、身頃と別に動く袖かは絵から判断する。色が同じ、対称に見える、同時に着脱するという理由で結合しない。
2. strokes.json の各視点に各部品の線を別々に置く。対になる部品はトップレベルに `"pairs":{"sleeves":{"R":"sleeve_R","L":"sleeve_L"}}` の形で全組を記録する。正面と背面で画面上の左右が逆転しても本人の ID を保つ。隠れている面に線を作らない。左右の平均・反転・共用は禁止。片側が全く見えなければ推定として分け、実測済みに数えない。
3. 各面の境界画像で、身頃に袖や装飾が吸収されていないか、左右の各端、丈、袖口、取付位置を照合する。誤分割は測定線に戻る。生成前に各測定 ID と生成部品を一対一で対応させる。毛束は個別の lock_group で測る。着脱単位の統合は wardrobe だけで行う。
4. 袖は intent の各部品に `"role":"sleeve"` を記し、それぞれ対応する腕に所属させる。身頃と両袖には既存の立体造形を使う。正面の幅と位置は各部品の実測から、厚みは対応する側面から取る。帯や容器にも形状に合う立体を使い、panel は実際に独立した薄い布片に限る。生成後は measurement.json の source、pair、views を境界画像と照合する。

正面の画素を基準にする。正面・側面・背面の高さと縮尺を合わせ、斜めの資料は顔の丸みや取り付け方向の判断に使う。エージェントは同一部品に同じ名前を付け、各面で内部を通る線を指定する。[測定方法](measure.md)に従う。

    python -B scripts/measure_parts.py WORK/strokes.json WORK/measure
    python -B scripts/measure_locks.py WORK/hair.json WORK/locks

後者は毛束や紐を使う場合。境界画像・毛束画像を原画と照合し、誤分割は線を直して測り直す。測定JSONと隣の .source.json は対で保持する。元画像・線・測定結果の変更時は再測定する。

## 2　配置と着脱を先に決める

横に伸ばした腕や袖口は tube_x、手は hand としてそれぞれ別に測定する。指先方向 direction は画像の右なら [1,0,0]、左なら [-1,0,0]。手の甲 up と親指 thumb は原画の向きを指定する。長さ、太さ、手首の位置はスクリプトで求める。側面が見えない場合だけ reason と必要な depth_center を指定する。

visible は視点別の観測範囲。各行の [高さ,左端,右端の次] が複数あれば、その間に同じ部品があるとは限らない。AI は原画と部品の意味から次の構造を選ぶ。幅や形状を直接書き直さない。

配置の順序は全身で共通とする。

1. 測定表は変更せず、各視点の観測区間と遮蔽、補間した端、完全な推定を区別する。正面の断片だけから部品全体の幅を断定しない。
2. 生成前に covers の依存関係と高さ範囲を照合する。外側から内側へ、正面の見える端と既知の厚み・隙間による制約を伝える。途中の端が隠れていても制約は引き継ぐ。複数の制約は共通範囲を取る。
3. 内側から外側へ配置する。正面で見えている位置と輪郭を優先し、側面の奥行きや隠れた端を補う。開いた布は実際の布面・裏地で判定する。着脱単位を生成する前に配置の成立を確認する。
4. 不成立なら該当する高さの各面の観測区間、遮蔽の向き、支持範囲、布の種類を原画と照合する。根拠のある測定・意味付けの修正を全体に反映する。個別の座標指定、隙間の無効化、検査の省略は禁止。

- 新規生成時は covers の重なり範囲で外側の正面可視端から裏地と隙間を引き、完全に隠れた素体の推定位置を幅を保って収める。幅が収まらない場合のみ推定幅を縮める。部分的に隠れた衣装は隠れた端だけを補正し、front_constraints に変更前後を記録する。着せ替え時は既存素体を再推定しない。
- 全周を覆う部品は profile または shell。実測・推定とも covers 内の支持面と隙間、裏地、ひだから配置する。正面の可視端を固定し、側面と衝突するときだけ奥行きを拡張して depth_adjustments に高さと変更前後を記録する。正面の隠れた端の補完には infer_edges と reason を指定する。補完後も収まらなければ生成を止める。
- 周囲を回り込む前開きのケープなどは kind を cloth、opening を開口の半角（度）にする。facing は開口の向きで正面は 0。検査は実際に布がある面と裏地に行う。
- 花びらや垂れ布など独立した布片は {"id":"petal","kind":"panel","side":"back","layer":"outer","bone":"pelvis"} のように指定する。side は身体の前側なら front、後ろ側なら back。covers に支持部品を並べる。前後に別の布がある場合は測定IDを分ける。正面で分離した範囲は別々に残す。後ろ側に限り両面の origin があれば、正面の左右端の内側で背面から確認できた布を補う。隠れた接続や厚みは裏面・側面のプレビューでも確認する。

WORK/intent.json の最小構造例。実際は頭、手足、髪、小物などをすべて含める。frame は正面の中心、床、高さ。既存の reference、projection、rig 設定はトップレベルに置く。全身では原画比較用 reference を指定し、布の柄は projection から取る。

    {
      "frame":[250,760,740], "step":1.5,
      "measurements":"measure/parts.json",
      "parts":[
        {"id":"torso","layer":"base","bone":"chest"},
        {"id":"shirt","layer":"inner","bone":"chest"},
        {"id":"coat","layer":"outer","bone":"chest"},
        {"id":"pin","layer":"gear","bone":"chest","host":"coat"}
      ],
      "wardrobe":{
        "top":{"order":10,"slots":["top"],"parts":["shirt"],"covers":{"shirt":["torso"]}},
        "jacket":{"order":20,"slots":["outer"],"parts":["coat","pin"],"covers":{"coat":["shirt","torso"]}}
      }
    }

- id は測定ID。名称が異なる場合は source で対応させる。素体だけを base に置く。全身に必要な測定IDを省略しない。背景や二重計測などの除外は excluded に ID と理由を書く。未割当は生成前に停止する。
- 内側から順に order を付ける。衣装の covers は断面で包む部品の一覧。脚をまとめて包むなら左右の脚を両方指定する。必要に応じて {"parts":["torso"],"y":[120,240]} で重なる区間を指定する。厚みと gap（既定は1サンプル間隔）を確保できなければ停止する。断面検査は補間した高さと角度での近似。裾・開口・動作は生成後にも検査する。
- 装飾は支持部品より後に書く。立体の host 指定は正面の位置と厚みを保ち、前後位置を支持面から求める。背側は side に back を指定。貼り模様は kind を decal として輪郭から楕円を作る。取り付け先と一緒に外すものは同じ着脱単位に含める。
- 毛束はトップレベルに "lock_files":{"front":"locks/locks.json"} と "guides":[{"id":"volume","source":"hair"}] を置く。部品例は {"id":"bangs","kind":"strand","layer":"hair","bone":"head","source":"hair","host":"volume","lock_file":"front","lock_group":"hair_bangs"}。各面の測定群は別IDとし、同じ髪アイテムにまとめる。見えている幅や中心線を手で置換しない。
- 奥行き欠損時だけ depth_ratio と reason を指定する。必要なら depth_center を加える。側面の測定範囲は depth_measured を確認する。測定断面が全くない隠れた素体に限り hidden_rows と reason、色もない場合だけ hidden_color を使う。衣装の正面端が別部品に隠れた場合は infer_edges と reason を指定できる。内側の必要幅に足りない隠れた端だけを拡張し、変更前後を記録する。見えている端と食い違う場合は再測定する。
### 可視範囲と配置の確認

- 顔では目・眉・口などの実測範囲を支持面に含め、顎の奥行きを側面の可視肌の端だけで切らない。斜めの輪郭は従来のカメラ推定で照合する。
- 正面の開口が左右とも観測できる高さでは、左右それぞれの端を形状に応じた角度に変換する。開いた布と裏地は同じ奥行き量だけ動かし、内側の支持面との隙間を検査する。開口部の外形は原画と斜め表示で確認する。
- 正面で見えている素体を同じボーンの外装で覆わない。測定元の画像を投影する場合は部品の観測区間に限定し、完全に隠れた素体へ衣装の絵を転写しない。顔の二重写り、無地の面、髪への背景混入は画像で確認する。

## 3　個別生成と着せ替え

造形の合否は対象デザイン画で判断する。正面を最優先し、見える輪郭、比率、顔、衣装の位置と柄を照合する。側面・背面・斜めは奥行き、支持位置、隠れの確認に使う。過去版との一致は変更対象外の保持を確認するためだけに使う。

以下は gs-character-rig の scripts/wardrobe.py を使う。prepare は寸法と支持関係を解決するだけで形状はまだ作らない。measurement.json の units、測定元、隠れた部分の根拠、配置を確認する。design.json と plan.json は直接編集しない。

    python -B scripts/wardrobe.py prepare WORK/intent.json WORK/run
    python -B scripts/wardrobe.py make WORK/run/v1 body
    python -B scripts/wardrobe.py make WORK/run/v1 top
    python -B scripts/wardrobe.py assemble WORK/run/v1

top は wardrobe の着脱 ID の例。各 ID ごとに make する。順序は任意。各 units/ID/static.ply は全体投影と接触影の前の個別形状。assemble は各生成物を読み込み、可視性を考慮した投影と陰影処理を行う。full に全体比較、set に素体と装備の定義が出る。別の衣装を測る場合も素体と共通の原点・縮尺に揃え、strokes.json の frame と front.origin を合わせて measure_parts.py で測る。intent に "item_measurements":{"top":"new_top/parts.json"} と書き、交換する部品の ID を対応させる。別紙の前面にはその原画を使用し、元衣装の柄を他の面に流用しない。

## 4　全体確認と最大2回の修正

full/compare.png、outline.png、preview.png、顔のある場合は face.png もデザイン画と照合する。audit.json の status はファイル整合性であり造形の合否ではない。原画がなければ再現は未評価。unfinished を確認する。

    python -B scripts/wardrobe.py dress WORK/run/v1/set/body_only.json WORK/run/v1/bare
    python -B scripts/wardrobe.py dress WORK/run/v1/set/outfit.json WORK/run/v1/dressed --compare WORK/run/v1/bare
    python -B scripts/wardrobe.py move WORK/run/v1/dressed

move は静止検査合格後のみ。着脱は outfit の items を選び、同一素体向けの別装備に交換しても素体と骨格が変わらないことを確認する。計測や意味付けの修正は全体でまとめる。

    python -B scripts/wardrobe.py prepare WORK/intent.json WORK/run --correction "デザイン画に合わせて上着の測定線を修正"
    python -B scripts/wardrobe.py make WORK/run/v2 body --reuse WORK/run/v1
    python -B scripts/wardrobe.py make WORK/run/v2 top
    python -B scripts/wardrobe.py assemble WORK/run/v2

変更のない単位だけ --reuse を使う。寸法・取付先などが変わった場合はその単位を生成し直す。同じ出力先で v3 まで。未達を残したまま別フォルダでやり直して回数をリセットしない。既存版の限定更新には従来の character_layers.py と split を使える。
