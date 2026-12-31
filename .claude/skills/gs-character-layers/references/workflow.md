# 入出力と操作

このスキルは、リポジトリの中の gs-character-modeling、gs-character-rig、shared を使う。リポジトリの中から実行する。

作業フォルダー WORK は案件ごとに新しく作り、原画だけを sheet.png の名前で置いて始める。スキルを直した後や不合格の後のやり直しも、新しい WORK で測定から始める。別の案件や以前の試行で作った測定値、関節点、設定、輪郭、毛束を持ち込まない。外から使うのは、モデルの重み、ライブラリ、スキル付属の比率表（assets/body.json）だけ。

## コマンド

PYTHON は numpy、scipy、Pillow の入った Python のパスに置き換える。

    $py = 'PYTHON'
    $make = './scripts/make.py'
    & $py -B $make measure WORK
    # WORK/measured の領域とかけらの画像と原画を見て、WORK/parts.json と WORK/relations.json を書く
    & $py -B $make infer WORK
    # 未回答や矛盾で止まったら、一覧を見て答えを直し、infer を再実行する
    # 各コマンドの成功を確認してから次へ進む
    & $py -B $make place WORK
    & $py -B $make build WORK OUT
    # 別のキャラクターの服を着せるときだけ。どちらの WORK も place まで済ませておく
    & $py -B $make fit 服の持ち主のWORK 着る側のWORK 新しいWORK

measure には、モデルの場所が要る。引数か環境変数で渡し、スクリプトには書かない。

| 引数 | 環境変数 | 中身 |
| --- | --- | --- |
| --comfy | GS_COMFYUI_DIR | ComfyUI のフォルダー。SAM 3 の重みと、WD14 タグ付けモデルのカスタムノードを使う |
| --comfy-python | GS_COMFYUI_PYTHON | ComfyUI を動かす Python |
| --pose | GS_POSE_DIR | vision_runtime、pose_lib、face_lib を置いたフォルダー |

既定では CPU で動く。measure の --device cuda は SAM 3 と姿勢・顔の検出にだけ適用する。WD14 は常に CPU で動く。3つの図と小物1つの原画では、モデルの計算に、GPU（メモリー 8GB）で約2分、CPU で約20分かかった。どちらも同じ精度（32ビット）で計算する。測定の中断時は同じ原画で measure を再実行する。build の --step は、点を減らすときだけ指定する間隔（画素）。指定しなければ、面に決めた間隔で全部置く。fit の --units は移す単位の名前、--keep は着る側に残す単位の名前（髪など）。--units を省くと全部移す。

## ファイル

| 場所 | 中身 |
| --- | --- |
| WORK/measured | sheet.png（原画の写し）、figures.json（図の範囲）、tags.json（タグ）、words.json（探した言葉）、found（SAM 3 の答え）、points（関節と顔の点）、regions.json（領域の一覧）、pieces.json（かけらごとの面積、囲む四角、色、中に入る一番大きい円の半径、隣のかけらと境目の長さ）、pieces.npz（図の画像と、画素ごとの領域とかけらの番号。0 は「決まっていない」）、figure番号.png（番号付きの領域）、figure番号_r番号.png（その領域のかけらと番号） |
| WORK/parts.json | エージェントが書く部品の一覧 |
| WORK/relations.json | エージェントが書く、部品どうしの関係 |
| WORK/inferred、WORK/placed に共通 | inputs.json（measured/sheet.png の SHA-256 と、その工程の出力ファイルごとの SHA-256。記録自身と .png は出力の照合対象外） |
| WORK/inferred | measurements.json（画素から測った値）、eyes.json（答えに書かれた目の中心）、joints.json（関節の位置。手首は描かれた手に合わせて測った値、ほかはモデルの答えによる推定）、overlaps.json（どの部品とどの部品が、どのくらいの長さで接しているか、どれに囲まれているか。前後は入らない）、regions.npz（画素ごとの部品と色）、body.npz（顔・耳・手を含む素体の形と色の値）、body.json（骨、関節、推定の記録）、plans.npz（行範囲、確定した取付先、closed の形の値、flare の縁を求める式、飾りの厚み）、tables.npz（部品ごとに各図で使える範囲・輪郭・厚み）、figure.npz（部品ごとの色と輪郭線）、described.json（部品どうしの関係と、行ごとの幅。関係の表の limbs は、その部品が通す体の部位、paired は、左右に分ける部品かどうか、covers_bones は、その部品が覆う骨。holds は包む相手、hosts は付く相手、most は付く相手との前後を考慮して選んだ図、gap はすき間）、views.npz（最後の比較だけに使う図）、owners.png（画素ごとの部品を色で示した画像） |
| WORK/placed | placement.json（関係、骨、推定の根拠。部品ごとの around は、その部品が包む物のうち、別々に外れる物の一覧）、values.npz（部品ごとの形の値、色の値、面の細かさ、置く位置への移動）、ink.npz（色を取るための、図の位置と、部品ごとの色の表）、views.npz、owners.png（推論の結果の写し） |
| WORK/surface | surfaces.npz（部品ごとの面と色）。build の最初に、placed だけから作る。fit では、着せ替えた後の面を書く |
| OUT | units（部品ごとの点）、full（全部着せた姿）、set（着せ替え用）、compare.png、compare_head.png、bare_head.png、preview.png、body.png、differences.png、colors.png、parts.png、check.json、colors.json、outlines.json（部品ごとの、原画の輪郭とできた面のずれ） |

## parts.json

    {"parts": [
      {"id": "sleeve", "name": "ふくらんだ袖", "shape": "tube",
       "regions": {"front": ["r3", "r7"], "side": ["r2", "r5"], "back": ["r4", "r6"]}, "far": {"side": ["r5"]}, "reason": "両腕を包み、手首で終わる"},
      {"id": "buckle", "name": "ベルトの金具", "shape": "attached",
       "regions": {"front": ["r9.2"]}, "reason": "ベルトの領域 r9 の中に描かれている"}
    ]}

- 1行は1つの物。1つの図に離れて描かれていても、同じ行に書いた番号は全部で1つの物になる。別々の物は、左右の腕や脚に1つずつ付く物を除いて、別の行に書く。
- regions は、領域の番号（r9。領域の全部）か、かけらの番号（r9.2。そのかけらだけ）。両方に答えがある所では、かけらの答えを使う。同じ番号は1つの部品だけに書く。全部の領域に答えが要る。領域の番号を書かないときは、その領域のかけらを全部書く。答えのない領域があれば、infer は止まり、残っているかけらを全部示す。図は front、side、back、item（人物と別に描かれた小物）。
- far は、側面に見えている、反対側の腕や脚の、領域かかけらの番号。その部品の regions の side に書いた番号か、書いた領域の中のかけらだけを書く。図は side だけで、shape が tube、ear、hand の部品だけに書ける。書かれていない領域は、手前の腕や脚として扱う。
- 左右の腕や脚に1つずつ付く部品は、左右を1つの id で書く。スクリプトが右と左に分け、_R と _L を付ける。id の終わりに _R と _L は使えない。
- 頭、耳、首、手、目は、左右を合わせて1つずつ。shape は head、ear、neck、hand、eye。腕、脚、胴などに見えている肌は skin。
- 柄は pattern_of に、柄が付いている部品の id を書く。
- 左右の袖との接触量が全図で同点になり、飾りを本人の右袖に付ける場合の relations.json の例は {"badge":{"attached_to":"sleeves","host_side":"R","reason":"正面図で本人の右袖の縫い目に留め具が見える"}}。左なら "L" とする。infer を再実行し、配置前に取付先を確定する。
- shape の選び方と、relations.json の項目は procedure.md にある。

## 関節と顔の検出に使うライブラリ

作業用ライブラリはスキルに同梱しない。動作を確認した環境は Python 3.10、torch 2.4.0+cu121、torchvision 0.19.0+cu121、kornia 0.7.3、kornia_rs、packaging、safetensors、huggingface_hub 0.34.4 と、それぞれの依存ライブラリ。顔ライブラリの公式要件は Python 3.12 以上で、3.10 では取得したソースを直接参照した。既存環境と分け、配布や利用のときは各ライセンスを確認する。

- pose_lib は [ComfyUI-AnimePose](https://github.com/dalai2/ComfyUI-AnimePose/tree/315e758b17a578a7efb9b3eb95fdf4061d256866)。[重み](https://huggingface.co/mrpm/ComfyUI-AnimePose-weights)の anime_pose_head.safetensors と character_bg_seg.safetensors を vision_runtime に配置。torchvision の KeypointRCNN ResNet50 FPN COCO と ResNet101 のキャッシュも必要。
- face_lib は [anime-face-detector](https://github.com/hysts/anime-face-detector/tree/98a9fb480fa04bdd96acbe4d98da191a898267f3)。[HRNetV2](https://huggingface.co/hysts/anime-face-detector-hrnetv2) と [YOLOv3](https://huggingface.co/hysts/anime-face-detector-yolov3) の model.safetensors をそれぞれ hrnetv2.safetensors、yolov3.safetensors として vision_runtime に置く。

検出した点は、測る場所を探す目印と、隠れた所の推定にだけ使う。

## 隠れた素体

推論で素体の値を決め、配置ではその値を変えずに使う。素体は、関節をつなぐ骨のまわりに楕円の断面を並べ、その面を決めて作る。点は、すべての部品の面が決まった後に、生成の工程で1回だけ置く。出来合いの人体メッシュは使わない。隠れて測れない太さと骨の長さは、体の表 assets/body.json（MakeHuman の CC0 データから scripts/body_ratios.py で読み取った、身長に対する比率）の値を、測った関節に合わせる。手首は描かれた手に合わせて測る。ほかの関節はモデルの答えを使い、「推定」と記録する。隣り合う骨は、関節で同じ断面を共有する。骨の長さは左右で共有し、向きは左右別に求める。

- 見えている肌があれば、その値を使う。
- 服の輪郭は、はみ出さないための上限としてだけ使う。素体の形を服の形に合わせない。
- 手と耳がどの図にも見えないときも、必ず作り、「推定」と記録する。手は体の表の形にする。耳は、片方が見えていればその左右反転、両方見えなければ、測った目の高さから鼻の下までの高さで、頭の側面に置く。
- 関節が1つの骨格として成り立たないときは、NOTE に名前とずれを出して先へ進む。原画と比べるときに、その関節を確かめる。

scripts/checks.py は合成データの試験。scripts/drawing.py が、寸法のわかっている人物の図を描く。通っても、モデルの合格を意味しない。scripts/layers.py に WORK を渡すと、できた面を調べ、内側の部品が外側の部品より外に出ている所を一覧にする。
