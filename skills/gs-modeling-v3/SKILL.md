---
name: gs-modeling-v3
description: 正面デザイン画からローカルの speridlabs IDOL と TripoSplat（ComfyUI）で新規に静的3D Gaussian Splatting PLYを作り、正面が原画に近いほうを採る。今回の計測による全身輪郭、承認済みの真横画による顔の断面、毛束接合、前髪の浮き調整と固定カメラ比較に使う。Use for fresh IDOL/TripoSplat splats and measured multi-view corrections.
---

# GS Modeling v3

## 生成を独立させる

- 入力はユーザーが今回指定した正面画と承認済み補助図だけ。別キャラクター、過去の出力、以前の測定値、リグ、顔テンプレートを流用しない。モデルの既定ウェイトは使用可。生成済みキャッシュの採用、下記2つ以外の生成器、別視点の無断生成は禁止。
- 静的な標準PLY（IDOL・TripoSplat）が対象。v1/v2の自動後処理、可動アイ、リグ付与、既存パッケージの編集は行わない。ポイント番号が変わる処理を既存の可動モデルに適用しない。
- Python 3.10以上の作業環境で `python -m pip install -r requirements.txt`。別途、ローカルの公式IDOL SDKと対応するPyTorch、必要なウェイト・アクセス権があるPythonを `GS_IDOL_PYTHON` または `--idol-python` で指定。同一環境なら省略可。必要に応じてHF_HOMEを指定し、既存ウェイトだけで実行する場合はHF_HUB_OFFLINE=1。TripoSplat は ComfyUI（コアの TripoSplat ノード）で動かす。`--comfy-url`（`GS_COMFY_URL`、既定 http://127.0.0.1:8193）で応答があればそれを使い、なければ `--comfy-python` `--comfy-main` `--comfy-model-paths`（`GS_COMFY_PYTHON` `GS_COMFY_MAIN` `GS_COMFY_MODEL_PATHS`）で今回だけ起動し、終わったら止める。IDOL の生成が終わってから起動するので VRAM は取り合わない。どちらかの生成器が失敗したら candidates/<名前>/generation.log に残して停止する。黙って片方だけで続けない。片方だけ使うときは `--engines idol` などで明示する。
- 出力はリポジトリの `work/<案件>/<新しい実行名>` など未作成のパスを選ぶ。以下はスキル直下からの例。配布先ではスクリプトの位置を基準に読み替える。

```sh
python scripts/run.py front.png work/project/run01
```

1. 透過付き正面PNGを推奨。指、毛先、飾りの欠けを確認。IDOL と TripoSplat を同じシード・同じ点数で1回ずつ新規実行する（既定 `--engines idol,triposplat`）。それぞれを正面から描き、原画と重ねてシルエットIoU・色差ΔE・SSIMを測る。3つのうち多くで勝ったほうを採り、同数ならIoUで決める。結果は selection.json と selection.png に残る。どちらが合うかはデザイン次第で、決め打ちしない。既定は65,536点、IDOL 50ステップ（TripoSplatはワークフロー既定）、自動の新規シード。必要なら `--seed`、`--points`、`--steps` を指定。生成だけなら `--generate-only`。上書き不可。途中失敗を成功扱いしない。
2. 原画のコピー、request.json、candidates/<生成器>/（generation.log、未編集のraw.ply、camera.json）、selection.json、採用した生成器のraw.plyとcamera.json、run.json、final.plyを区別する。通常はraw.npz、qa.png、qa.jsonも出る。生成だけで依頼を満たせばここで終了。
3. 補正を行うときは [計測形式](references/measurements.md) を読む。今回のデータを測定し、根拠と仮定を別々に記録する。対象範囲が曖昧なら当該工程を保留する。自動で顔や髪を判定する機能はない。
4. 現在の実行ディレクトリを指定して測定を反映する。rawから毎回指定した全工程を順に再生する。別実行のrun.jsonを取り込まない。追加工程の計測前には、それ以前の設定で一度出力して点番号を確認する。

```sh
python scripts/run.py work/project/run01 work/project/pass01 --refine --config measures.json
```

## 採否を決める

- 生成後の出力だけからQAを作る場合は `--refine` のみでよい。各行が処理段階、列は正面・45度・90度・反対45度。正投影で、向きは生成物から決める。上下は raw.ply の体の縦軸（足元から首の手前までの断面の中心を結んだ線）を測り、正面の水平方向だけ、IDOLはyaw、TripoSplatは出力の決まった向き（+Xが正面、-Yが上）を使う。IDOLの予測pitchは原画を見た角度なので使わない。測った傾きは qa.json の up に残る。遠近の強い絵は近似になる。位置・縮尺を前後で変えない。45度はフィットに使わない。
- 顔は中立面の法線と側面の形、目の回り込み、顎と首、正面の表情を分けて調べる。髪は実際の根元、両横、背面、斜め後ろ、遊び毛の隙間を回転で確認する。凍結点が一致しても、新しい点による遮蔽を目視確認する。指標だけで採用しない。
- 報告には使った図、生成成功の有無、スキップ、仮定、目視した角度、未検証範囲、悪化、成果物のパスを含める。試作と必要な改善を区切り、際限なく再生成しない。
- 開発用チェックは `python scripts/test_cli.py`。合成テストは実IDOLもComfyUIも起動しない。

## 目視判断と再計算（手動）

顔を作ったときは face-check.png の上段が中立色、下段が原画投影。どちらも顔面単独。髪を含む qa.png と併せて見る。次を自動判定したとは報告しない。

1. 正面か横の寸法がずれたらカメラ登録と対応点を先に点検する。次に該当する幅または奥行きを再計算する。
2. 正面と横が一致して中立色の45度だけ崩れたら、両方の輪郭を保ち、該当断面の曲率と隣接断面へのつながりを調整する。45度を正解画像としてフィットに混ぜない。
3. 中立色は自然で色付きだけ崩れたら、形状を固定して投影位置、色の混合、輪郭の内寄せ、前髪の遮蔽を見直す。投影調整で遮蔽が直らなければ未解決と明記する。
4. 1回の改善後もそのキャラクターらしさが判別できなければ止める。斜め設計が別途必要と伝え、承認なしに生成しない。

履歴なしでレビューする場合は [REVIEW.md](REVIEW.md) から始める。
