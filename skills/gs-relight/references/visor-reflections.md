# 動画のバイザー反射

既存の Gaussian Splat を撮影した映像へ、視点に応じた環境の反射を合成する。処理対象は暗い曲面バイザー。元映像とシーンの PLY は読み取り専用で使い、元音声は FFmpeg のストリームコピーで引き継ぐ。

## 入力

- 固定フレームレートの元映像と、対応する Spark アニメーション JSON。各フレームの `camera`（`width`、`height`、`target`、`distance`、`pitch`、`fov`）、`yaw`、`extraTransforms` を使う。元映像の先頭に対応するマニフェスト行が途中の場合は `--start-frame` を指定する。
- 反射させる環境の Spark 座標系の PLY。被写体の点群をこのファイルに混ぜない。距離とボクセルサイズはシーンと同じ単位で設定する。
- バイザーのフィット結果。頭部ローカルの Z-up、-Y 正面で、`panel_center_xz`、`panel_radii_xz`、`surface_coefficients` を格納する。係数の順序は `1, u, v, u², uv, v²`、`u=(x-cx)/rx`、`v=(z-cz)/rz`、出力は `y`。点群の表示面に二次曲面を当てて使う。目のレイヤーなど、頭部に追従する `extraTransforms` の添字を `--head-transform-index` に指定する。

## 実行

リポジトリルートで OpenCV、NumPy、SciPy、Pillow と FFmpeg が利用できる環境から実行する。

```powershell
python skills/gs-relight/scripts/reflect_visor_video.py --video work/shot/base.mp4 --shot work/shot/shot.json --scene work/shot/scene_spark.ply --panel work/shot/visor.json --head-transform-index 1 --output work/shot/visor_on.mp4 --preview work/shot/visor_comparison.png
```

`--strength` は反射の強さ、`--voxel-size` と `--max-distance` は環境の探索範囲に合わせる。元映像にフェードがある場合は `--fade-in` と `--fade-out` に秒数を合わせる。照明付きマニフェストでは、フレームごとのヘッドライト位置・向き・強さを反射サンプルの明るさにも使う。

視線と二次曲面の解析法線から反射線を求め、環境点群をボクセル化した色をサンプルする。合成はバイザーの投影範囲と元画素の色で絞り、シアンの発光眼を保護する。明るい材質のバイザー、重なりの多いショット、発光色がシアン以外の目では、この色によるマスクが合わない場合がある。使うカットでは、同一フレームの比較画像で映り込みとフレーム外への漏れを確認する。
