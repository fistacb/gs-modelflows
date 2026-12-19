# 段階 2: 生成（2〜4 シードを比べて選ぶ）

- 入力: `01_input/front_rgba.png` → 出力（確定）: `02_gen/chosen.ply`, `02_gen/choice.md`（選んだ理由）
- 途中: `02_gen/seeds/seed_<n>.ply`, `02_gen/seeds_sheet.png`
- 順序: 数値の検査（点数・NaN・高さ 1.0）→ シード比較シートで選ぶ → 候補が拮抗したときだけユーザーに相談

## 生成器（既定 Idol、TripoSplat に切り替え可）

生成器は Idol（既定）と TripoSplat から選べる。どちらもローカル ComfyUI の中で動く。設定ファイルの `"generator": "idol" | "triposplat"`、または `step0_generate_ply.py --generator triposplat`（環境変数 `GS_GENERATOR`）で切り替える。後の工程（正規化以降）は同じ。Idol を既定にした理由：TripoSplat は真横から見ると前後に倒れることがあり、Idol では出なかった（ユーザー確認）。正面デザインとの一致も Idol が色・模様で上（2026-12-05、3 シード平均：ΔE 23.4 対 28.9、SSIM 0.204 対 0.145、シルエット IoU はほぼ同じ 0.820 対 0.815）。

| | Idol（既定） | TripoSplat |
|---|---|---|
| 実行 | ComfyUI のカスタムノード `IdolImageToSplat`（[idol_api_workflow.template.json](../resources/idol_api_workflow.template.json)：`LoadImage → InvertMask → Idol`）。全シードを 1 回のプロンプトで出し、モデルは 1 回だけ読む | ComfyUI 標準の TripoSplat ノード（[triposplat_api_workflow.template.json](../resources/triposplat_api_workflow.template.json)） |
| 点数 | `32,768〜1,048,576` の 32 の倍数（既定 `262,144`） | 標準 `65,536`、細密 `262,144` |
| 背景 | 段階 1 の RGBA をそのまま渡す（アルファがあればそれを使い、なければ内部の BiRefNet で抜く。`mode: synthetic`） | 段階 1 で抜いた画像を渡す |
| 出力 | `step0_raw_{N}_idol_s{seed}.ply` と `_camera.json`・`_input.png`（ComfyUI の `output/3d/` から `outputs/` に取ってくる） | `step0_raw_{N}_s{seed}.ply` |
| 正規化 | `step1_normalize.py`（既定 `--source auto`：同じ場所に `*_camera.json` があれば idol として扱い、予測カメラで正面を -Y に向ける） | `step1_normalize.py`（`_camera.json` がなければ triposplat 扱い。明示は `--source triposplat`） |
| 準備 | 下の「Idol ノードの入れ方」 | ComfyUI＋TripoSplat ノード |
| VRAM・時間 | 最大約 7.2 GB。実行前にノードが ComfyUI の他のモデルを降ろす。Triton がない Windows では torch.compile を自動で切る（RTX 2070 SUPER・262,144 点・50 ステップで 1 シード約 16.5 分） | ComfyUI 次第 |

```bash
python scripts/step0_generate_ply.py --config <cfg.json> --seeds 46,102,7
python scripts/step1_normalize.py <work>/outputs/step0_raw_262144_idol_s46.ply <seed_46.ply>   # --source は自動判定
```

### Idol ノードの入れ方（1 回だけ）

1. ComfyUI の venv に [idol-sdk](https://github.com/speridlabs/idol-sdk) を入れる：`<venv>\Scripts\python.exe -m pip install -e <idol-sdk>`（入れる前に `pip freeze` を控えておく。diffusers・huggingface_hub の版が変わる）。
2. [resources/comfyui_nodes/ComfyUI-Idol](../resources/comfyui_nodes/ComfyUI-Idol) を ComfyUI の custom_nodes にコピーする。`--base-directory` を付けて起動しているときは `<base-directory>\custom_nodes` に置く（本体フォルダの custom_nodes は読まれない）。
3. Hugging Face で `facebook/dinov3-vith16plus-pretrain-lvd1689m` と `black-forest-labs/FLUX.2-dev` の利用に同意し、`hf auth login`（ユーザーが行う）。
4. キャッシュを C 以外に置くときは、コピーしたノードの `idol_env.json` に `{"hf_home": "D:/…/hf-home"}` を書く（起動前に HF_HOME を設定し、既存のログイン token を引き継ぐ）。
5. ComfyUI を再起動し、`/object_info/IdolImageToSplat` が空でないことを確かめる。

ComfyUI を使わずに動かすときは、設定 `idol.runner: "standalone"` と `idol.python`（idol-sdk を入れた venv の python.exe、環境変数 `GS_IDOL_PYTHON`）・`idol.hf_home` を指定する（[idol_runner.py](../scripts/idol_runner.py)）。

迷ったら同じ原画で両方を 2 シードずつ作り、手順 3 の比較シートに並べて選んでよい（`choice.md` に生成器も書く）。

## 手順

1. ComfyUI の `--base-directory` 配下に `custom_nodes`, `models`, `user`, `input`, `output`, `temp` を作ってから起動し、[step0_generate_ply.py](../scripts/step0_generate_ply.py) で 2〜4 シードを生成する（Idol は既定 `262,144` 点。TripoSplat は標準 `65,536` 点、細密・高頭身キャラは `262,144` 点。[character_conditions.md](./character_conditions.md)）。
2. 各シードを [step0_inspect_ply.py](../scripts/step0_inspect_ply.py) → [step1_normalize.py](../scripts/step1_normalize.py) で正規化する（生成器は `_camera.json` の有無で自動判定。直立・Z-up・-Y 正面・高さ `1.0`・`nan_or_inf == 0`）。数値で落ちたシードはレンダーしない。
3. 残ったシードを固定の撮影セット（全身 `0° / 90° / 180°`、顔 `0° / +60°`。[render_views.py](../scripts/render_views.py)、2 体目以降は `--ref` に 1 体目を渡して同じ尺度にする）で撮り、[make_sheet.py](../scripts/make_sheet.py) で `seeds_sheet.png` 1 枚にまとめて比べる。
4. **細部ではなく、姿勢・正面の比率・顔と頭の厚み・背面の破綻の少なさで選ぶ。** 細部はプロシージャルに直せるが、姿勢・厚み・比率の崩れは段階 3 の修正回数を大きく増やす。[check_candidate.py](../scripts/check_candidate.py) の真横の傾き・浮遊点も判断材料にする。
5. 選んだシードを `chosen.ply` として保存し、`choice.md` に候補ごとの一言と選んだ理由を書く。

## 確定の条件

- 数値（点数・NaN・高さ）が通り、比較シートで選んだ理由が記録されている。
- 全シードで同じ破綻（顔が平たい・背面の板など）が出る場合は、原画側の問題を疑い段階 1 に戻る。
