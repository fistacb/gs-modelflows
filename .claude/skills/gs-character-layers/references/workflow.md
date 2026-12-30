# 入出力と操作

このスキルは、リポジトリの中の gs-character-modeling、gs-character-rig、shared を使う。リポジトリの中から実行する。

作業フォルダー WORK は案件ごとに新しく作り、原画だけを sheet.png の名前で置いて始める。スキルを直した後や不合格の後のやり直しも、新しい WORK で計測から始める。別の案件や以前の試行で作った測定値、関節点、設定、輪郭、毛束を持ち込まない。外から使うのは、モデルの重み、ライブラリ、スキル付属の比率表（assets/body.json）だけ。

## コマンド

PYTHON は numpy、scipy、Pillow の入った Python のパスに置き換える。

    $py = 'PYTHON'
    $make = './scripts/make.py'
    & $py -B $make draft WORK
    # 領域の画像を見て WORK/parts.json を書く
    & $py -B $make find WORK      # parts.json に inside があるときだけ
    # 原画を見て WORK/relations.json を書く
    & $py -B $make measure WORK
    & $py -B $make place WORK
    # undecided（まだ決まっていない関係）の行が出たら WORK/relations.json に書き足し、measure と place をもう一度実行する
    & $py -B $make build WORK OUT
    # 別のキャラクターの服を着せるときだけ。どちらの WORK も place まで済ませておく
    & $py -B $make fit 服の持ち主のWORK 着る側のWORK 新しいWORK

draft と find には、モデルの場所が要る。引数か環境変数で渡し、スクリプトには書かない。

| 引数 | 環境変数 | 中身 |
| --- | --- | --- |
| --comfy | GS_COMFYUI_DIR | ComfyUI のフォルダー。SAM 3 の重みと、WD14 タグ付けモデルのカスタムノードを使う |
| --comfy-python | GS_COMFYUI_PYTHON | ComfyUI を動かす Python |
| --pose | GS_POSE_DIR | vision_runtime、pose_lib、face_lib を置いたフォルダー |

既定では CPU で動く。GPU のメモリーが空いていれば --device cuda を付ける。3つの図と小物1つの原画の draft は、GPU（メモリー 8GB）で約2分、CPU で約20分かかった。どちらも同じ精度（32ビット）で計算する。途中で止まったら、同じコマンドで続きから進む。build の --step は、点を減らすときだけ指定する間隔（画素）。指定しなければ、面に決めた間隔で全部置く。fit の --units は移す単位の名前、--keep は着る側に残す単位の名前（髪など）。--units を省くと全部移す。

## ファイル

| 場所 | 中身 |
| --- | --- |
| WORK/draft | figures.json（図の範囲）、tags.json（タグ）、words.json（探した言葉）、found（SAM 3 の答え）、points（関節と顔の点）、regions.json と figure番号.png（番号付きの領域） |
| WORK/parts.json | エージェントが書く部品の一覧 |
| WORK/relations.json | エージェントが書く、部品どうしの関係 |
| WORK/measured | measurements.json（画素から測った値）、inferred.json（モデルの答え）、overlaps.json（接し方と前後）、regions.npz（画素ごとの部品と色）、tables.npz（配置が使う範囲・輪郭・厚み）、figure.npz（部品ごとの色と輪郭線）、described.json（部品どうしの関係と、行ごとの幅）、views.npz（最後の比較だけに使う図）、open.json（見つからない部品と名前のない領域）、owners.png |
| WORK/placed | placement.json（関係、骨、推定の根拠）、surfaces.npz（部品ごとの面と色）、outlines.json（輪郭のずれ）、views.npz と open.json（計測の結果の写し） |
| OUT | units（部品ごとの点）、full（全部着せた姿）、set（着せ替え用）、compare.png、compare_head.png、bare_head.png、preview.png、body.png、differences.png、colors.png、parts.png、check.json、colors.json |

## parts.json

    {"parts": [
      {"id": "sleeve", "name": "ふくらんだ袖", "word": "puffy sleeve", "shape": "tube",
       "regions": {"front": ["r3", "r7"], "side": ["r2"], "back": ["r4", "r6"]}, "reason": "両腕を包み、手首で終わる"},
      {"id": "buckle", "name": "ベルトの金具", "word": "buckle", "shape": "attached",
       "regions": {}, "inside": {"front": ["r9"]}, "reason": "ベルトの領域の中に描かれている"}
    ]}

- regions は下書きの領域の名前。図は front、side、back、item（人物と別に描かれた小物）。
- inside は、その部品が含まれている領域の名前。find が word で探し直す。
- 腕と脚に付く部品は、左右を1つの id で書く。スクリプトが右と左に分け、_R と _L を付ける。id の終わりに _R と _L は使えない。
- 頭、耳、首、手、目は、左右を合わせて1つずつ。shape は head、ear、neck、hand、eye。
- 柄は pattern_of に、柄が付いている部品の id を書く。
- shape の選び方と、relations.json の項目は procedure.md にある。

## 関節と顔の検出に使うライブラリ

作業用ライブラリはスキルに同梱しない。動作を確認した環境は Python 3.10、torch 2.4.0+cu121、torchvision 0.19.0+cu121、kornia 0.7.3、kornia_rs、packaging、safetensors、huggingface_hub 0.34.4 と、それぞれの依存ライブラリ。顔ライブラリの公式要件は Python 3.12 以上で、3.10 では取得したソースを直接参照した。既存環境と分け、配布や利用のときは各ライセンスを確認する。

- pose_lib は [ComfyUI-AnimePose](https://github.com/dalai2/ComfyUI-AnimePose/tree/315e758b17a578a7efb9b3eb95fdf4061d256866)。[重み](https://huggingface.co/mrpm/ComfyUI-AnimePose-weights)の anime_pose_head.safetensors と character_bg_seg.safetensors を vision_runtime に配置。torchvision の KeypointRCNN ResNet50 FPN COCO と ResNet101 のキャッシュも必要。
- face_lib は [anime-face-detector](https://github.com/hysts/anime-face-detector/tree/98a9fb480fa04bdd96acbe4d98da191a898267f3)。[HRNetV2](https://huggingface.co/hysts/anime-face-detector-hrnetv2) と [YOLOv3](https://huggingface.co/hysts/anime-face-detector-yolov3) の model.safetensors をそれぞれ hrnetv2.safetensors、yolov3.safetensors として vision_runtime に置く。

検出した点は、測る場所を探す目印と、隠れた所の推定にだけ使う。

## 隠れた素体

素体は、関節をつなぐ骨のまわりに楕円の断面を並べ、その面を決めて作る。点は、すべての部品の面が決まった後に、生成の工程で1回だけ置く。出来合いの人体メッシュは使わない。隠れて測れない太さと骨の長さの比率は、assets/body.json の表（MakeHuman の CC0 データから scripts/body_ratios.py で読み取った、身長に対する比率）を出発点にし、原画の測定値に合わせる。隣り合う骨は、関節で同じ断面を共有する。骨の長さは左右で共有し、向きは左右別に求める。

- 見えている肌があれば、その値を使う。
- 服の輪郭は、はみ出さないための上限としてだけ使う。素体の形を服の形に合わせない。
- 手と耳がどの図にも見えないときも、手は比率表の形、耳は目と顎の位置から推定して作る。
- 関節が1つの骨格として成り立たないときは、NOTE に名前とずれを出して先へ進む。原画と比べるときに、その関節を確かめる。

scripts/checks.py は合成データの試験。scripts/drawing.py が、寸法のわかっている人物の図を描く。通っても、モデルの合格を意味しない。
