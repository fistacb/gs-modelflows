# 入出力と操作

このスキルは既存のローカル 3DGS エンジンを利用する。リポジトリの中から実行する場合、場所は自動で見つかる。別の場所に導入したスキルから実行する場合は、環境変数 GS_MODELFLOWS に shared と skills を含むリポジトリのルートを指定する。旧版の resolve、front_plan、fit_layers、wardrobe prepare は呼ばない。スクリプト内の関数と権限を確認し、作業先は案件ごとに分ける。

PowerShell ではスキルのルートから次のように実行する。WORK は案件の実際のパス、PYTHON は numpy、scipy、Pillow の入った Python のパスに置き換える。

WORK は案件ごとに新しく作り、原画だけを置いて始める。スキルを直した後や生成に失敗した後のやり直しも、新しい WORK で測定から始める。失敗した WORK は原因を調べるために読むだけにする。別の案件や以前の試行で作った測定値、関節点、設定、輪郭、毛束を持ち込まない。plan は、WORK の外にあるファイル、別の原画、別の測定から作った入力を見つけると止まる。外から使うのは AI モデルの重み、ライブラリ、スキル付属の比率表だけ。

    $py = 'PYTHON'
    $flow = './scripts/flow.py'
    $env:PYTHONPATH = (Resolve-Path WORK/sam_runtime).Path
    # 原画を見て、各面の切り抜き範囲と背景色を draft.json に書く
    & $py -B $flow views WORK/draft.json WORK/views.json
    & $py -B $flow segment WORK/views.json WORK/pool --runtime WORK/sam_runtime --grid 12
    # 原画と候補を見て pool/assignment.json を編集
    & $py -B $flow measure WORK/pool/assignment.json WORK/measure
    # 原画と照合し、合格時だけ measure/inspection.json を記録
    # 関節点を detect で求めて原画と照合し、body.json を書く
    & $py -B $flow body WORK/body.json WORK/body
    # body/body.png を原画と照合
    & $py -B $flow plan WORK/intent.json WORK/run
    & $py -B $flow build WORK/run/v1
    & $py -B $flow dress WORK/run/v1 WORK/look1 top
    & $py -B $flow review WORK/run/v1 WORK/findings1.json

## 測定

### CPU 分割と意味付け

推論時だけ onnxruntime が必要。既存環境にない場合は指定 Python で pip install --target WORK/sam_runtime onnxruntime を使う。動作確認版は 1.23.2。WORK/sam_runtime は共用可能。以下の MobileSAM ONNX をリンク名で保存する。公開 SHA-256 と一致する組だけを CPUExecutionProvider で読む。

- [encoder.onnx](https://huggingface.co/comicbox/mobilesam-onnx/resolve/main/mobile_sam_image_encoder.onnx)
- [decoder.onnx](https://huggingface.co/Acly/MobileSAM/resolve/main/sam_mask_decoder_multi.onnx)

draft.json の sheet は入力相対パス。透過または background（6桁RGB）と threshold（背景とのRGB絶対差の和の上限）を指定。front、side、back 各面に crop=[左,上,右の次,下の次]、側面には facing=1 または -1 を置く。各面の尺度と高さをそろえ、小物が切れていないか確認する。別図の小物は共通座標に位置合わせする。印は不要。

views は draft.json に frame と origin を加えて views.json に書き出す。どちらも原画の輪郭から計算し、手で入力しない。frame は正面中心 x、床 y、帽子や髪を含む人物の高さ。正面の中心は左右反転と最もよく重なる位置、背面の中心は左右反転した正面と最もよく重なる位置、側面の中心は各高さの中点の中央値。表示される span は各面の上端と下端で、面の間で大きく違えば縮尺か切り抜きを直す。segment は、値が原画からの計算と違えば止まる。

grid は長辺の探索分割数。例の12は粗い試行用で、必要な最小部品の幅や実測結果で増減する。IoU 0.9 は類似候補の表示重複を減らす用途に限る。

番号付き画像でマスクを識別する。番号は面・試行ごとに独立。全身と部分で重複する候補もある。regions.json の residual は全候補が拾わなかった前景で、部品とは限らない。まとめて捨てない。分割不足なら該当面に prompts を追加し、新規出力先で segment を再実行する。例 [[[x,y,1],[u,v,0]]] は crop 内のローカル座標で、同一候補に含める点と除外する点。目、耳、首、留め具など小さな部品は、その面の zooms に {"crop":[左,上,右,下],"prompts":[...]} を並べる。crop の範囲だけを拡大して分割する。座標はどれも面の crop 内のローカル座標。

assignment.json の regions と sha256 を保ち、views の各面に次の形式の行を並べる。

    {"id":"sleeveR","meaning":"着用者の右袖","take":[6,11]}

take はその面の候補番号の和集合。重複使用は cut を付けた行だけに許す。上の行から画素を確保するので、細部を先に、大きな領域を後に置く。同じ部品は全視点で同じID。正面と背面では身体の左右が画面上で逆になる。背景と確認した領域だけ background として理由を meaning に書く。欠測部品を背景や親に吸収させない。

必要なときだけ使う項目:

- 行の cut は、1つの候補を線で分ける。{"line":[[x,y],[x,y]],"keep":[x,y]} の line は原画座標の折れ線、keep は残す側の1点。肌のつながった顔と首など、色の境目がない所に使う。線の位置の根拠を meaning に書く。
- 眉、口、鼻のように1〜3画素の線や点で描かれた部品は、take の代わりに line を書く。[[x,y],...] は原画座標で、線の端と途中の点。点なら1つ。スクリプトが点の間の最も暗い経路を求め、線の太さを測る。
- 行の component を true にすると、最も大きいひと続きの領域だけを使う。
- 行の solid を true にすると、幅1〜2画素の細い筋を除く。隣の飾りの縁取りが混ざった帯などに使う。ひもや毛先など、実際に細い部品には使わない。
- 全体の supplement は、追加で作った候補集合の regions と sha256。番号は最初の候補の続きになる。
- 全体の complete を "nearest" にすると、未割り当ての画素を同じひと続きの前景の中で最も近い部品に入れる。入れた画素は completion.png と inferred_runs に残る。隣の部品との境目に入れた画素は visible に入れず、位置と幅の実測として扱わない。広い未割り当てをこれで埋めない。
- 全体の props は、人物と別に描かれた小物。id、meaning と、人物の切り抜きに重ならない crop を書く。

### 測定の合否

measure は再分類せず採用画素から測定する。coverage.json の overlap は先行行が取得済みの画素数。マゼンタは未割り当てで、残れば parts.json は作らない。各面の赤い境界と原画を同じ位置で照合し、顔の要素、左右、衣装の縁、模様、接触部、隠れ、飾り、小物、切り抜き外を点検する。必要なら別の出力先へ再測定する。合格時にエージェントが inspection.json の views に視点別の確認内容、identity に部品一覧と左右・対応関係の確認結果を文章で記録し、accepted を true にする。source は変更しない。測り直したら inspection.json も新しく書く。以前の記録を写さない。合否は原画との照合だけで決め、以前の測定や生成結果との一致を理由にしない。正面と背面で左右が逆の部品があれば measure が止まる。それ以外の意味の正しさは機械検査の対象外。

parts.json と parts.source.json、原画・設定・候補・割当・照合資料は維持する。observations.json の visible は [y,左端,右端の次] の列で、離れた区間を保持する。geometry は外接矩形、重心、画素分布の主軸角。主軸は関節方向や毛流れそのものではない。hidden は遮蔽候補。採用番号は measurement.json の mask_regions に残る。位置と奥行きは可視区間と根拠付き推定から解き、投影は部品自身の観測区間を使う。decal は正面の実測区間から貼付形状、色、支持面の沈み込みを決める。

隠れた素体の推定ガイドは body の出力だけを使う。手描きの輪郭を指定すると plan が止まる。素体以外の推定ガイドは従来の measure STROKES.json OUT を使える。書式は gs-character-modeling/scripts/measure_parts.py 冒頭。毛束は measure_locks.py を使う。既存の印方式の案件を再現する場合だけ intent に legacy_strokes=true を明示する。新規の実測には使わない。

## intent.json

- トップレベルは frame、step、measurements（measure/parts.json）、parts、wardrobe。実制作では reference に原画の sheet と各視点の origin・crop、顔の比較範囲 face を置く。projection は同じ sheet、front、right または left、back を使用する。数値は画像計測値と出力解像度に従う。各パスは intent の親から解決する。未使用 ID は excluded に理由付きで残す。
- 部品は id、bone、layer、meaning、structure を持つ。id は独立した識別子。測定 ID が異なる場合は source、左右対は互いの ID を pair に書く。素体は base、顔の特徴は face、それ以外は必ず着脱単位に所属させる。依存先を先に列挙する。単位は order の小さい順に配置する。各単位は parts、order、slots、covers を持つ。covers は外側 ID ごとに内側 ID の配列、または parts と実測した重なりの高さ範囲 y を指定する。閉じた布で内側が見える場合は覆い方を見直す。
- 例として、次の要素は完全に隠れた腕の意味と推定根拠を表す。参照先は実際に測った ID に置き換える。アンカーは部位の幅・奥行きを示す領域を指定する。

```json
{
  "id": "upper_arm",
  "layer": "base",
  "bone": "upper_arm",
  "meaning": "袖に覆われる上腕",
  "structure": "肩と肘の接続方向に沿い可動域を確保する",
  "estimate": {
    "basis": ["shoulder_band", "elbow_band", "wrist_skin"],
    "reason": "上腕は袖に隠れ、肩と肘の境界と露出した手首が確認できる",
    "anchors": ["shoulder_band", "elbow_band"],
    "color_from": "wrist_skin"
  }
}
```

- estimate.basis は判断に使った実測 ID の列。reason は推定理由。guide は別途 guides で指定した推定ガイド測定表内の ID。推定ガイドは推測した境界を示す別レイヤーであり、元の原画と同じ frame・原点・視点の符号を用いる。観測用と異なる ID を使う。anchors は上から下へ並べた2領域以上。正面と側面の幅を単調性を保つ補間で結ぶ。明示した guide が優先される。
- 隠れた端は、starts_with（指定した部品の上端から）、ends_with（指定した部品の下端まで）、below（指定した部品が見えている一番下の行より下から）で、測定した部品を基準に決める。
- 腕・脚・胴に沿う衣類は kind を bones とし、estimate.around に沿わせる素体の ID を上から順に並べる。幅は骨に直角に読む。from_joint を true にすると、見えていない付け根の関節から始まる。スカートやブーツに隠れるタイツのように、内側へ続く衣類に使う。
- 左右の対で片方の側面しか見えない場合は、pair と depth_from に反対側を指定する。上下の端をそろえて奥行きを写す。
- 裾が曲線に見える閉じた布は kind を cloth とする。正面と背面で見えている裾の高さが角度ごとの長さになる。
- back_as_guide は対応済み背面の幅を隠れた範囲の根拠にする。depth_from は同じ高さの別部品の側面を使う。interpolate_side は側面が観測された高さの間だけ補間する。follow_support は内側から必要な奥行きを求める。根拠のない外挿は行わない。color_from は同材質の実測 ID。推定にも正面の観測区間を削る権限はない。
- kind は profile、shell、cloth、panel、strand、decal、hand、tube_x、bones。離れた区間の間も続く根拠がある場合だけ estimate.between を continuous とする。前開きは cloth、opening を true、between を opening とする。開口の両端を測れない場合は前後の布片を別 ID に分け、panel に side と covers を指定する。panel は自由端を含む側面の根拠も必要。表面の飾りは host と side（front または back）。gap は原則 step、明示する場合は gap_basis を残す。
- 毛束は lock_files のラベルを lock_file に指定し、必要なら lock_group、host を与える。手は direction、up、thumb を向きから指定する。横向きの腕は tube_x。輪郭の切れた指の間を全幅として膨らませない。
- 顔は structure に form.md の7項目を記載し、face に quarter_measurements、pairs、singles、cheek、turn を設定する。pairs は部位ごとの左右 ID 配列、singles は単独 ID。目・眉等の2対以上と側面の単独目印が必要。目、鼻、口は host 付き decal、眉は role を brow とした strand。推定ガイドと局所形状用の relief_marks を必要箇所に結びつける。従来のカメラ解法で成立しない場合は対応点と隠れを再点検する。形状の根拠を黙って捨てない。

同一着脱単位、同一ボーン、同一測定 ID の前後の panel は両外端を接続する。別 ID の対応は同じ join 名で明示する。内側の開口は閉じない。意図的に独立した布片だけ free_edge を指定する。端の並び、高さ、支持面との隙間が成立しない場合は形状の解釈に戻る。

## 配置・生成・比較

plan は配置前の観測と推定、配置後の設計、着脱関係と由来を版別に保存する。measurement.json の parts から bounds の visible、fixed、depth、initial、resolved を追う。checksums.json と照合し、計画を手編集した状態での生成を防ぐ。位置と形状の依存関係を一度確認してから build に進む。

dress の末尾には着用する単位名を空白区切りで並べる。元の素体を再生成せず bare と dressed を比較する。別の衣装に交換する場合は、リポジトリ内 skills/gs-character-rig/scripts/wardrobe.py の dress で set/base.json と互換な独立生成済み set/items の記述子を組み合わせる。ベースの異なる部品を強引に流用しない。

full/preview.png、比較画像、顔、audit.json、bare、dressed を照合する。比較資料のない視点では未評価と理由を明示する。findings1.json は front、side、back、quarter、face、outfit、bare、collisions、cause、evidence を持つ。evidence は比較画像と測定 ID、変更前後の値。原因と変更対象をまとめ、同じ WORK/run で次を実行する。

    & $py -B $flow plan WORK/intent2.json WORK/run --correction "比較から特定した原因と修正内容"
    & $py -B $flow build WORK/run/v2

同じ出力先で再比較する。ID を分割・変更した場合は replaced に旧 ID と対応先を記録し、全構成要素を目視照合する。review の metric_change は描線再現の差であり造形の合否を保証しない。v3 で終了する。

scripts/checks.py は合成データの回帰試験。実モデルの合格実績とは区別する。


## 隠れた素体を骨格から作る

body は、関節点・測定結果・衣装の範囲から素体全体を一度に求め、推定ガイドとして出力する。素体は、関節をつなぐ骨のまわりに楕円の断面を並べ、その表面に直接スプラットを置いて作る。メッシュは使わない。隠れて測れない太さと骨の長さの比率だけを assets/body.json の数値表（MakeHuman の CC0 データから読み取った、身長に対する比率）から取る。隣り合う骨は関節で同じ断面を共有する。骨の長さは左右で共有し、向きは左右別に求める。スコアの低い関節点ほど影響が弱い。

body.json の項目は次のとおり。パスは body.json の親から解決する。

```json
{
  "frame": [300, 900, 880],
  "build": "female",
  "measurements": "measure/parts.json",
  "landmarks": "points/landmarks.json",
  "landmark_review": "原画と照合した内容",
  "step": 2,
  "head": "face",
  "depth": {"wrist_right": "cuffR"},
  "waist": {"id": "belt", "y": [370, 384], "layers": ["belt", "skirt"], "side": {"id": "skirt", "y": [407, 413]}},
  "girth": {"shin_R": {"id": "tightsR", "layers": ["tightsR"], "y": [640, 725]}},
  "inside": {"torso": ["cape", "bodice"], "thigh_R": ["skirt", "tightsR"]},
  "feet": {"foot_R": ["bootR"], "foot_L": ["bootL"]}
}
```

- build は female、male、neutral。素体の部位は head、neck、torso、hips と、_R または _L を付けた upper_arm、forearm、hand、thigh、shin、foot。
- step は intent.json と同じ点の間隔。衣装の輪郭線から素体までの余白は、1枚につき step 1つ分とする。布の厚みを目で見積もって入力しない。
- head は側面でも測った顔の測定 ID。頭と胴の前後位置を決める。
- depth は、側面で手首や足首などが見えている測定 ID。領域の中心を関節の前後位置とする。片側しか写っていない側面を反対側の手足に使う場合は、姿勢が左右で同じことを原画で確かめる。
- waist は、胴に密着したベルトやウエスト部分。id と y に正面の幅を読む部品と高さ、side に側面の前後を読む部品と高さを書く。側面で前の輪郭線しか見えない場合は side に "edge": "front" を加える。layers は、測った輪郭線と肌の間にある衣類の測定 ID をすべて並べる（測った部品自身を含む）。胴の幅・厚みと、骨盤の前後の位置をここから決める。指定しないと前後の位置は顔だけから推定するため、お尻がスカートに当たりやすい。密着した衣類がある場合は必ず指定する。
- girth は、肌か密着した衣類で太さが分かる部位。y は両側の輪郭線が本物と確認できた高さの範囲。衣類の場合は layers も書く。指定のない部位は反対側、なければ指定済みの部位の平均に従う。
- inside は、その部位が原画で外にはみ出してはならない測定 ID をすべて並べる。別の部品に隠れた縁は制限に使わない。並べた ID のうち1つでも写っていない視点では、人物全体の輪郭を制限に使う。
- feet は履物の測定 ID。足は向き・長さ・幅を履物に合わせる。側面に写っていない足は、写っている足の大きさに合わせる。

出力は parts.json（ID は body_ と部位名）、skeleton.json（関節の検出位置と採用位置、骨の長さ、太さ）、body.png（原画との重ね合わせ。水色は検出した関節、赤は採用した関節）。関節が1つの骨格として成り立たない、衣装からはみ出す、骨の左右差が大きい、部位がつながらない場合は parts.json を出さずに止まる。理由と body.png を見て、関節点・側面の位置合わせ・衣装の領域のどれが誤りかを直す。検査の数値を緩めない。

intent.json では guides にこの parts.json を指定する。別の推定ガイドと併用する場合は配列にする。素体の部品は estimate.guide に body_torso などを指定し、axis_points は付けない。顔を別に測る場合の頭蓋は body_cranium を使う。素体の部品は、推定ガイドの骨に沿って自動で作られる。前腕などが水平に近く、高さごとの幅で表せない場合は kind を bones にする。手は estimate.wrist_point と estimate.forearm で先端につながる。

## 関節・顎の推定補助

正面に単独の人物を置いた views.json または reference と frame のある intent.json を使う。推論は測定と独立し、配置時に統合する。作業用ライブラリはスキルに同梱しない。

    $env:PYTHONPATH = "WORK/vision_runtime;WORK/pose_lib;WORK/face_lib"
    & $py -B $flow detect WORK/views.json WORK/points --runtime WORK/vision_runtime --device cuda

CPUを選ぶ場合は --device cpu。テスト環境は Python 3.10、torch 2.4.0+cu121、torchvision 0.19.0+cu121、kornia 0.7.3、kornia_rs、packaging、safetensors、huggingface_hub 0.34.4 と各依存ライブラリ。顔ライブラリの公式要件はPython 3.12以上で、3.10では取得したソースを直接参照した。既存環境と分け、配布や利用時は各ライセンスを確認する。

- pose_lib は [ComfyUI-AnimePose](https://github.com/dalai2/ComfyUI-AnimePose/tree/315e758b17a578a7efb9b3eb95fdf4061d256866)。[重み](https://huggingface.co/mrpm/ComfyUI-AnimePose-weights)の anime_pose_head.safetensors と character_bg_seg.safetensors を vision_runtime に配置。torchvision の KeypointRCNN ResNet50 FPN COCO と ResNet101 のキャッシュも必要。
- face_lib は [anime-face-detector](https://github.com/hysts/anime-face-detector/tree/98a9fb480fa04bdd96acbe4d98da191a898267f3)。[HRNetV2](https://huggingface.co/hysts/anime-face-detector-hrnetv2) と [YOLOv3](https://huggingface.co/hysts/anime-face-detector-yolov3) の model.safetensors をそれぞれ hrnetv2.safetensors、yolov3.safetensors として vision_runtime に置く。

landmarks.png と原画を照合し、取り違え・無効点・遮蔽・絵柄によるずれを確認する。landmarks.json の points は原画座標の [x,y,score]。採用時に intent の landmarks に JSON 相対パス、landmark_review に照合内容を記す。同じ原画、正面 crop、frame に限る。正のスコアだけでは採用しない。

- 本人基準の左右ごとに、既存の推定ガイドを持つ profile の estimate.axis_points に上から下へ並ぶ二関節の名前を記す。例 ["hip_right","knee_right"]。肩から肘、膝から足首も同様。水平な腕など高さで表せない区間には適用しない。正面が完全に隠れた区間のみ幅を保って中心を関節軸へ寄せる。実測境界と単独の端点を固定する。連続する二部品に同名の終点・始点を指定すると、その関節を共有して中心を補正する。衣装の内側に収まらない場合は対象の変位を半減し、全配置を再計算する。検査が通らない場合は停止する。
- 水平な前腕 tube_x と hand の接続には、先に前腕を配置し、手の estimate.wrist_point に採用した手首の点名、estimate.forearm に前腕 ID を指定する。手首が前腕の投影内にある場合にだけ、その深度と直径を引き継ぐ。指先側の可視端から長さを求める。握りの関節角は個別に確認する。
- 顎は estimate.jaw_points に同一顔の画面左側から顎先を経て右側へ並ぶ5点を指定する。例 ["face0_0","face0_1","face0_2","face0_3","face0_4"]。可視区間を含むように推定縁だけを補い、眼窩・鼻・頬・奥行きは従来の実測と造形処理を維持する。
- measurement.json の parts で landmarks の採用点・移動係数、bounds の initial、landmark_proposal、resolved を対照する。変位の急変や衣装との交差があれば、採用点とガイドの対応に戻る。隠れた体形の幅・厚みを2D骨格だけから決めない。

