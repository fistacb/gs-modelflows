CPU生成は [README](../README.ja.md) を参照。IDOL・ComfyUIによる旧生成手順は任意です。

[English](SETUP.md) | 日本語

# 環境構築ガイド（`gs-modelflows`）

新規の人型・マスコット制作は[推奨スキルの選び方](../README.ja.md#推奨スキルの選び方)から始めてください。どちらも IDOL や Spark を導入せずに CPU で生成できます。

人間およびコーディングエージェント（Antigravity / Claude Code / Codex）が、ゼロから依存環境をセットアップするためのガイドです。
どのフローが実行可能な状態かは、いつでも `python check_env.py` で確認できます。

---

## 1. Python 環境（全フロー必須）

Python 3.10 以上が必要です。

```bash
pip install -e ".[all]"
```

これにより `numpy`, `scipy`, `pillow`, `opencv-python`, `imageio`, `imageio-ffmpeg`, `scikit-image`, `torch` がインストールされます。
`gs-to-mesh` で GPU 高速化を使う場合、`check_env.py` で `torch_cuda` が `false` であれば、お使いのドライバに合った CUDA 対応版の PyTorch をインストールしてください。

---

## 2. Spark GPU レンダラー（`gs-modeling` QA・`gs-to-sprite` で必須）

**Node.js 18 以上** および **Google Chrome / Chromium** が必要です。

```bash
cd renderer/spark_demo
npm install
npm run sync-vendor
```

スキルをグローバルにインストールした場合（`python install_skills.py --target all`）は、別ワークスペースからでも `capture.mjs` を参照できるよう、環境変数 `GS_SPARK_DIR` に `renderer/spark_demo` の絶対パスを設定してください：

```bash
# Example (Linux/macOS)
export GS_SPARK_DIR="/path/to/gs-modelflows/renderer/spark_demo"

# Example (PowerShell)
$env:GS_SPARK_DIR = "C:\path\to\gs-modelflows\renderer\spark_demo"
```

---

## 3. Blender CLI（`gs-to-mesh`・`gs-modeling` リグプレビューで必須）

**Blender 4.2 以上**（Blender 5.1 で動作確認済み）をインストールし、`blender` に `PATH` を通すか、環境変数 `GS_BLENDER_BIN` で実行ファイルのパスを指定してください。

---

## 4. 画像から 3DGS を生成する環境

`gs-to-sprite` と `gs-to-mesh` は既存の `.ply` / `v1/` があれば生成器 **なし** で動作します。
正面画像から IDOL で初期形状を推定する場合は、`gs-modeling-v3` がローカル SDK を直接呼び出します。ComfyUI は不要です。

### 4a. ローカル IDOL SDK

`gs-modeling-v3` は外部の ComfyUI サーバを経由せず、ローカル Python 環境の [speridlabs/idol-sdk](https://github.com/speridlabs/idol-sdk) を直接呼び出します：

1. 専用の Python 3.10+ venv（または同一環境）に CUDA 対応 PyTorch と [idol-sdk](https://github.com/speridlabs/idol-sdk) をインストールします（`pip install -e <idol-sdk>`）。
2. Hugging Face で `facebook/dinov3-vith16plus-pretrain-lvd1689m` と `black-forest-labs/FLUX.2-dev` の利用条件に同意し、`hf auth login` します（重み `speridlabs/idol` は初回実行時に自動取得、VRAM は最大約 7.2 GB）。
3. 別 venv に入れた場合は、環境変数 `GS_IDOL_PYTHON` にその Python 実行ファイルパスを設定します（任意で `HF_HOME` も指定可。既存キャッシュのみで動かす場合は `HF_HUB_OFFLINE=1`）：

```bash
# Linux/macOS
export GS_IDOL_PYTHON="/path/to/idol-venv/bin/python"

# PowerShell
$env:GS_IDOL_PYTHON = "C:\path\to\idol-venv\Scripts\python.exe"
```

4. `python check_env.py` で `"legacy_flow_readiness": { "gs-modeling-v3": true, "gs-rig-v3": true }` になることを確認します。

**v3 の最小コマンド（正面透過 PNG → 静的 PLY → リグ付き `v1/`）**：

```bash
# 1. 新規 3DGS 生成（静的 PLY + QA シート出力）
python old/gs-modeling-v3/scripts/run.py front_rgba.png work/my-char/run01

# 2. 計測ベースのリギング＆v1/ パッケージ出力（既存下流スキル互換）
python old/gs-rig-v3/scripts/run_rig.py work/my-char/run01 work/my-char/rig01 --plan work/my-char/rig_plan.json --auto-repair
```

> 単体動作チェック（実 IDOL を起動しない合成テスト）：
> `python -B old/gs-modeling-v3/scripts/test_cli.py` / `python -B old/gs-rig-v3/scripts/test_cli.py`

---

### 4b. ローカル ComfyUI（任意：旧 v1 フロー / 静的プロップ / TripoSplat 用）

旧 v1 フローの `old/gs-modeling/scripts/step0_generate_ply.py` や TripoSplat を使う場合のみ、ComfyUI（`>= 0.41.0`）をポート `8188` で起動します（別ポートは `GS_COMFYUI_URL` で指定）。

#### ComfyUI 内で IDOL を使う場合

`step0_generate_ply.py` の既定は **speridlabs Idol** です（`"generator": "idol"`。`"generator": "triposplat"` または `--generator triposplat` で切り替え）。Idol は同梱のカスタムノード `IdolImageToSplat` で同じ ComfyUI の中で動きます：

1. ComfyUI の Python 環境に [idol-sdk](https://github.com/speridlabs/idol-sdk) を入れます（`<venv>/python -m pip install -e <idol-sdk>`）。diffusers・huggingface_hub の版が変わることがあるので、先に `pip freeze` を控えてください。
2. `old/gs-modeling/resources/comfyui_nodes/ComfyUI-Idol` を ComfyUI の `custom_nodes` にコピーします（`--base-directory` で起動しているときは `<base-directory>/custom_nodes`）。
3. Hugging Face で `facebook/dinov3-vith16plus-pretrain-lvd1689m` と `black-forest-labs/FLUX.2-dev` の利用条件に同意し、`hf auth login` します。
4. （任意）Hugging Face のキャッシュを別の場所に置くときは、コピーしたノードの `idol_env.json` に `{"hf_home": "<パス>"}` を書きます。
5. ComfyUI を再起動し、`/object_info/IdolImageToSplat` が空でないことを確かめます。

動作確認（旧 v1）：

```bash
python old/gs-modeling/scripts/step0_generate_ply.py --config character_config.json --image front_rgba.png --seed 46
```

#### TripoSplat を使う場合（任意）

TripoSplat を使う場合は、設定の `"generator": "triposplat"`、または上の動作確認コマンドに `--generator triposplat` を追加します。優先順位は CLI の `--generator` → 環境変数 `GS_GENERATOR` → 設定ファイル → 既定の IDOL です。

ComfyUI 公式の TripoSplat チュートリアル（[https://docs.comfy.org/tutorials/3d/triposplat](https://docs.comfy.org/tutorials/3d/triposplat)）を参考に、**TripoSplat** 用ノードおよび `old/gs-modeling/resources/triposplat_api_workflow.template.json` が参照するモデル重みを `ComfyUI/models/` 配下の各フォルダへ配置します：

| ファイル名 | 保存先（`ComfyUI/models/` 配下） | 役割 | ダウンロード先 | ライセンスの根拠 | ライセンス |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `triposplat_fp16.safetensors` | `diffusion_models/` | TripoSplat UNet（拡散モデル本体） | [VAST-AI/TripoSplat](https://huggingface.co/VAST-AI/TripoSplat/blob/main/diffusion_models/triposplat_fp16.safetensors) | [VAST-AI/TripoSplat](https://huggingface.co/VAST-AI/TripoSplat) | MIT |
| `triposplat_vae_decoder_fp16.safetensors` | `vae/` | TripoSplat VAE デコーダー | [VAST-AI/TripoSplat](https://huggingface.co/VAST-AI/TripoSplat/blob/main/vae/triposplat_vae_decoder_fp16.safetensors) | [VAST-AI/TripoSplat](https://huggingface.co/VAST-AI/TripoSplat) | MIT |
| `dino_v3_vit_h.safetensors` | `clip_vision/` | CLIP Vision エンコーダー | [VAST-AI/TripoSplat](https://huggingface.co/VAST-AI/TripoSplat/blob/main/clip_vision/dino_v3_vit_h.safetensors) | Meta 公式（[facebook/dinov3-vith16plus-pretrain-lvd1689m](https://huggingface.co/facebook/dinov3-vith16plus-pretrain-lvd1689m) / [DINOv3 License](https://ai.meta.com/resources/models-and-libraries/dinov3-license/)） | DINOv3 License（Meta 独自ライセンス。商用利用は可、軍事用途は禁止、再配布時はライセンスの同梱が必要） |
| `flux2-vae.safetensors` | `vae/` | VAE（潜在表現エンコード） | [VAST-AI/TripoSplat](https://huggingface.co/VAST-AI/TripoSplat/blob/main/vae/flux2-vae.safetensors) | Black Forest Labs 公式（[bfl.ai/blog/flux-2](https://bfl.ai/blog/flux-2) / [black-forest-labs/flux2](https://github.com/black-forest-labs/flux2)） | Apache 2.0（BFL 公式）。※ミラーによっては非商用ライセンス（FLUX.2-klein-9B 由来など）と表記されているため、**公式または Apache 2.0 と明記された配布元から入手すること** |
| `birefnet.safetensors`（任意） | `background_removal/` | 背景除去（ニューラル前処理） | [VAST-AI/TripoSplat](https://huggingface.co/VAST-AI/TripoSplat/blob/main/background_removal/birefnet.safetensors) | [ZhengPeng7/BiRefNet](https://huggingface.co/ZhengPeng7/BiRefNet) | MIT |

※各ライセンスの最新の条件は原文を確認してください。

- （任意）`step0_prep_image.py` の代わりにニューラル背景除去を使いたい場合は、ComfyUI に **BiRefNet** を導入してください。
- （任意）環境変数 `GS_COMFYUI_DIR` に ComfyUI のルートディレクトリを設定すると、`gs-to-mesh/scripts/extract_density_mesh.py` が組み込みの PyTorch フォールバックの代わりに ComfyUI の GPU `_splat_density` カーネルを利用します。

---

## 5. セットアップの確認

```bash
python check_env.py
```

診断結果は現行スキルが `flow_readiness`、旧版が `legacy_flow_readiness` に表示されます。
