# 画像と素体を計測してから仕立てる

1. checklist で着用範囲を確定。設計画の正面と分解図を見て、重ならない画像領域を指定する。背景と線が近い、ほかの部品とつながる場合は同じ寸法の白前景マスクを用意する。箱の座標、対応する軸・留め位置、部品の意味は自動推定しない。
2. design の drawing に下記の形式で領域を登録。box は画像の左上から右下まで（終点を含まない）。place は衣装単体での中心X、上端Y、最大幅、高さ、手前Zで共通の資料尺度。画像とマスクは設計ファイルからの相対パス。初期抽出は四隅の背景色との差と最大連結領域。background、threshold、seed（画像座標）、fill=false、mask を指定可能。別視点は同じ部品を同じ上下範囲で囲う。

```json
{
  "drawing":{"image":"sheet.png","regions":{
    "top":{"box":[40,10,160,210],"place":[0,0,120,200,0],
      "body":{"host":"chest","range":[0,1],"waist_on_sheet":95,"ease":0.03}},
    "cape":{"box":[210,10,430,310],"place":[0,0,220,300,0],
      "side":{"box":[450,10,570,310]},"back":{"box":[580,10,800,310]}},
    "pin":{"box":[10,300,30,320],"place":[0,35,20,20,0],"depth_ratio":0.25,"attach":"top"}
  }}
}
```

3. 身頃、腕、足は body.host の骨軸断面で前後端を別々に取得。range はその軸の始終、waist_on_sheet は配置尺度での着用者腰幅。ease は片側のゆとり（腰幅比）。volume=true と depth_ratio を併記すれば膨らみを許す。リボンなどは attach に先に定義した親を指定し、背面なら rear=true。側面しかない場合は side_scale で視点の倍率を合わせる。body も側面もない部品の depth_ratio は推定値とする。
4. 各 parts 要素に "trace":{"region":"top","range":[0.1,0.95],"pins":[0,0.4,1],"color":0.65} を記載。range は抽出した縦範囲の使用区間。pins の位置では元の型の幅・奥行きを維持し、その間を画像断面に従って変形。flare で原画の実寸比を使う場合は reference_width に同倍率の腰幅ピクセルを指定。mount は幅から高さと厚みを算出するだけで、原画の複雑な形状は復元しない。単体で完成した装飾にはこの近似を適用しない。shape=false は色だけ、color=0 は形だけ。別途造形する装飾を二重転写しない。画像を結び付けない部品は unmeasured.json に出る。手続き造形の縁や留め具も含むので個別に確認。
5. 着用時は profile に body_depth を追加可能。front、back、thickness は腰幅比で前後のゆとりと片面厚み。volume=true は解析した体の前後区間と設計上の区間の和を覆う。drawing 有効時の follow はこの処理が既定。体から離れる裾や襟、硬い小物に一律適用しない。review.json の depth_before_clearance は追加干渉処理前のローカル座標。
6. finish.py を実行。drawing/measurements.json の rows は行、中心、幅、奥行き。host_z は素体の実測前後端。各領域の PNG は左から資料、前面の点投影、重ね合わせ。白は一致、赤は不足、水色は余分。IoU 0.9 未満または RGB 平均誤差12超なら着付け前に停止する。この検査は抽出した範囲の転写確認であり、抽出ミスや側面の正しさは判定できない。
7. drawing/garment.ply と garment.png は各走査線の楕円断面による単体確認。分解図由来の重なり、側面の段差、左右反転や取付位置を目視。裏資料がない部位の背面は前面由来。着用版は単体の計測表と色を各パネルに移して再サンプリングする。単体 PLY と着用版は同じ点列ではない。最終判定は [全身と細部](whole-look.md) で行う。

## 原画座標での採寸

新規の loop は結び目の外接矩形 knot [左,上,右,下] と輪の下端 loop_bottom をシート全体のピクセル座標で読む。band_thickness は帯の生地厚を正面図と同尺度のピクセルで指定し、側面が無ければ推定と記す。例は書式のみ。他の画像に数値を流用しない。

```json
{"construction":"loop","landmarks":{"knot":[498,625,512,644],"loop_bottom":650,"band_thickness":3}}
```

gusset は縫い目に直交する方向で外周、縫い目中心、線の端の3点を読む。間隔と線の半幅が立体形状に反映される。

```json
{"construction":"gusset","landmarks":{"seam":[[149,660],[152,660],[153,660]]}}
```

奥行きは body、side、depth_ratio の順に参照する。計測断面の最大厚を立体の基準にする。正面からの膨らみや折り方は近似。drawing/measurements.json の depth_source を確認する。loop の asset.visibility は結び目の点も別集計し、全体と結び目の双方が max_hidden 以下の候補を採る。accessories.json の focus_hidden と実画像を照合する。

scripts/fit_defaults.json は素材と検査の既定値。材料の厚みは腰幅比、他の物性は無次元。materials の各材質で thickness、compressibility、stiffness、drape を上書きできる。接触は許容する沈み込みを compression で指定する（drawing の領域では place と同じ単位、asset では腰幅比）。0 は最も深い接触点を基準に押し出す。未指定時は圧縮なし。外れ点がある場合はマスクと接触範囲を再確認する。

設計の quality で size、offset、outside、hem、section の最大誤差比と min_iou の下限を指定できる。size、offset、outside、min_iou、hem は視点ごとの quality で上書き可。判定は review.json の limits で確認する。deadband は更新しない相対誤差、gain は補正率、max_step は一回の寸法変更率上限。原画の領域検査には領域別 min_iou、max_rgb_mae（8ビット階調）を使う。基準は検査前に固定する。
