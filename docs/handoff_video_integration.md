# Handoff: 動画制作システム（Claude 管理）向け 3DGS リライト・レンダリング・リソース連携仕様

このドキュメントは、台本ベースでスクリプトから動画を生成するシステム（Claude 管理側）が、`gs-modelflows`（3DGS アセット工房側）の **リライト・高速レンダリング・ポーズ転写・アセット構造** をそのまま安全に呼び出すための連携仕様書です。

---

## 1. 役割分担（境界）

| 担当 | 所有範囲 |
| :--- | :--- |
| **Claude 側（動画システム）** | アセットカタログ / リソース管理、キャッシュ掃除、台本→カット割り、シーン光源に応じた `relight` / `vork` バッチ呼び出し、コンポジット・動画エンコード |
| **`gs-modelflows` 側（アセット工房）** | 3DGS キャラ生成・リギング (`v1/`)・静的プロップ (`v1_prop/`)・ステージ構築、`relight_ply.py` / `vork_render.py` / `pose_from_video.py` 等の単機能 CLI 実装 |

---

## 2. 必須の実行環境・地雷回避ルール

- **Python**: `C:\Users\chiro\anaconda3\envs\PyTorch\python.exe`（PyTorch CUDA / scipy / PIL / skimage 導入済み、`cv2` は未導入）
- **`vork` バイナリ**: `D:\3dgs-doll-poc\tools\vork\vork.exe`
- **必須環境変数**（Cドライブ空き容量圧迫防止・通知無効化）:
  ```powershell
  $env:VORK_CACHE_DIR = "D:\3dgs-doll-poc\tools\vork_cache"
  $env:VORK_NO_UPDATE_NOTIFIER = "1"
  ```
- **【重要】VRAM 競合ルール**:
  PyTorch で CUDA を確保した **同一プロセス内** から `vork.exe` を起動すると、キャッシュアロケータが VRAM（RTX 2070 SUPER 8 GB）を掴んだままになり `vork` が **`exit status 4`** で落ちることがあります。
  **PyTorch 処理（ポーズ転写等）と `vork` レンダリングは別サブプロセスで順次実行してください。**
- **一時・キャッシュファイル**: すべて **`D:` ドライブ配下** に出力してください（Cドライブ残量が少ないため）。

---

## 3. アセットのディレクトリ契約（リソース管理向け）

完成版アセットの正本ライブラリは Google Drive ローカルマウントの **`G:\マイドライブ\3DGS_Assets\`** に格納されています。
まず **`G:\マイドライブ\3DGS_Assets\catalog.json`** を読み込むことで、全キャラ・プロップ・印刷用 STL の一覧と相対パスを自動取得できます。

```text
G:\マイドライブ\3DGS_Assets\
├── catalog.json                            # 全完成アセットのマニフェスト
├── characters\<asset_id>\v1\               # リグ済みキャラ（master.ply, rig_skeleton.json, skin_weights.npz, meta.json）
├── props\<pack>\<prop_id>\v1_prop\         # 静的プロップ（prop.ply, meta.json / Z=0 接地済み）
└── print_stl\<asset_id>\                   # 3D プリント用 Z-up STL / GLB / QA 画像
```

### A. リグ済みキャラクター（`v1/` パッケージ）
例: `G:\マイドライブ\3DGS_Assets\characters\hood-01\v1\`
```text
v1/
├── master.ply              # 基準ポーズの Z-up 3DGS .ply（または master_open.ply）
├── rig_skeleton.json       # ボーン階層・初期位置
├── skin_weights.npz        # 事前ベイク済みハーモニック DQS ウェイト（あれば最速）
└── meta.json               # 任意メタデータ
```

### B. 静的プロップ・地形（`v1_prop/` パッケージ）
```text
v1_prop/
├── prop.ply                # 実寸スケール・底面中央ピボット（Z=0 接地済み）
└── meta.json               # サイズ・バウンディングボックス・カテゴリ
```

### C. リライト済みキャッシュの推奨管理ルール（Claude 側）
`relight_ply.py` は **ジオメトリ（xyz / scale / rot / opacity）を 100% 無変更** のまま色（`f_dc_*`）のみ書き換えます。
そのため、以下のように **ハッシュまたは `(asset_id, pose_id, preset, style)` キーでキャッシュ** すると、同じカットや再レンダリング時にリライトをスキップできます。
```text
<video_project>/cache/relit/<asset_id>__<pose_id>__<preset>_<style>.ply
```

---

## 4. 利用できる CLI / Python API

スクリプトの SSoT は `D:\gs-modelflows\skills\` 配下です。

### ① 3DGS リライト（`gs-relight`）
ファイル: `D:\gs-modelflows\skills\gs-relight\scripts\relight_ply.py`

**CLI 呼び出し例**:
```powershell
& "C:\Users\chiro\anaconda3\envs\PyTorch\python.exe" `
  "D:\gs-modelflows\skills\gs-relight\scripts\relight_ply.py" `
  --ply "<input.ply>" `
  --out "<output_relit.ply>" `
  --preset sunset `
  --style anime `
  --auto-emissive-cyan
```

- `--preset`: `sunset` | `moonlight` | `torch` | `forest` | `night_ambient`
- `--style`: `realistic`（ファンタジー/PBR調） | `anime`（セル調・色相維持）
- `--auto-emissive-cyan`: 青〜シアン系の宝石・魔石を自動検出し発光＋局所点光源を付与
- `--delight <float>`: 事前デライト強度（省略時: `realistic=0.25`, `anime=0.12`）
- `--blend-original <0.0-1.0>`: 元色とのブレンド率
- `--face-protect <0.0-1.0>`（Python API: `face_protect=1.0`）: `style="anime"` の顔保護強度。夜のランタンなど点光源シーンで顔がのっぺり浮くのを防ぎたい場合は **`0.5`** 付近を推奨（目の黒ずみ防止は自動維持）
- `--ambient-scale <float>`（Python API: `ambient_scale=1.0`）: プリセット環境光の倍率（例: `night_ambient` に `0.08`）

**Python API（シーン固有の点光源を渡したい場合）**:
台本上の松明・焚き火・街灯など、ワールド座標の点光源を動的に当てたい場合は `relight()` を直接インポートして `world_point_lights` を渡せます。
```python
import sys
from pathlib import Path
sys.path.insert(0, r"D:\gs-modelflows\skills\gs-relight\scripts")
from relight_ply import relight

relight(
    src_ply=Path("in.ply"),
    dst_ply=Path("out.ply"),
    preset_name="night_ambient",
    style="realistic",
    world_point_lights=[
        {"pos": [0.35, -0.40, 0.85], "color": [1.0, 0.55, 0.22], "strength": 1.6, "radius": 1.4}
    ],
)
```

---

### ② 高速バッチレンダリング（`vork_render.py`）
ファイル: `D:\gs-modelflows\skills\gs-modeling\scripts\vork_render.py`

1 回の `vork render` 起動で複数カット・複数フレームをまとめて描画します（48 フレーム約 8 秒・透過 RGBA / 16-bit 深度 / 法線出力対応）。

```python
import sys
from pathlib import Path
sys.path.insert(0, r"D:\gs-modelflows\skills\gs-modeling\scripts")
from vork_render import render_batch_vork

shots = [
    {
        "plys": [Path("stage.ply"), Path("char_relit.ply")],
        "is_z_up": True,              # 3DGS 標準 Z-up -> Y-up 自動変換
        "target": [0.0, 0.55, 0.0],   # Y-up 注視点
        "distance": 2.2,
        "yaw": 15.0,                  # 0=正面(+Z), 正で右回り
        "pitch": 6.0,                 # 正で俯瞰
        "fov": 30.0,
    },
]

outputs = render_batch_vork(
    work_dir=Path(r"D:\tmp_render\cut_01"),
    shots=shots,
    width=1280,
    height=720,
    background="transparent",         # 透過背景（または "#101420"）
    profile="std/draft",              # プレビュー高速 / 本番は "std/default" 等
    channels=("color",),              # ("color", "depth", "normal") も可
)
# outputs[0]["color"] -> レンダリング済み PNG の Path
```

**`vork` シーン JSON を直接書く場合の注意点**:
- アニメーショントラックは `"interpolation": "STEP"`（大文字）かつ `"keys": [[t, val], ...]`（`"keyframes"` ではない）
- ノード表示切替はノード自身ではなく `scene.animation` で `["nodes", node_name, "visible"]` にキー打ちする

---

### ③ 動画・画像からのポーズ転写（`gs-pose-from-ref`）
リグ済み `v1/` キャラに参照動画の動きを転写し、フレームごとの `.ply` 連番を生成します。
- 単画像: `D:\gs-modelflows\skills\gs-pose-from-ref\scripts\pose_from_ref.py`
- 動画連番: `D:\gs-modelflows\skills\gs-pose-from-ref\scripts\pose_from_video.py`

```powershell
& "C:\Users\chiro\anaconda3\envs\PyTorch\python.exe" `
  "D:\gs-modelflows\skills\gs-pose-from-ref\scripts\pose_from_video.py" `
  --char-v1 "D:\3dgs-doll-poc\work\hood-01\05_rig\v1" `
  --ref-video "<ref_motion.mp4>" `
  --out-dir "<out_dir>" `
  --fps 12
```
出力 `<out_dir>\posed_plys\pose_0000.ply ...` をそのまま `relight_ply.py` → `vork_render.py` に流せます。

---

### ④ 環境音・空間足音の自動生成（`gs-audio`）
ファイル: `D:\gs-modelflows\skills\gs-audio\scripts\render_scene_audio.py`

台本・カット JSON から 48 kHz ステレオ WAV（環境音＋歩行軌跡に応じたステレオ定位・距離減衰・リバーブ付き足音）を自動合成します。`--sample-dir` に CC0 の短い WAV 素材を置けばハイブリッド差し替えも可能です。

```powershell
& "C:\Users\chiro\anaconda3\envs\PyTorch\python.exe" `
  "D:\gs-modelflows\skills\gs-audio\scripts\render_scene_audio.py" `
  --spec "<scene_audio.json>" `
  --out "<ambience_sfx.wav>"
```
- **環境音 (`ambience`)**: `wind`（突風ピーク・葉のざわめき）, `campfire`, `rain`, `river`, `cave_drone`, `room_tone`
- **足音材質 (`walks` / `events`)**: `stone`, `wood`, `gravel`, `grass`, `water`（左右パン・距離減衰を自動計算）
- **空間リバーブ (`reverb`)**: `none`, `outdoor`, `forest`, `room`, `stone`, `cave`

---

### ⑤ 3DGS 空間エフェクト生成（`gs-vfx`）
ファイル: `D:\gs-modelflows\skills\gs-vfx\scripts\generate_vfx_ply.py`

蛍・火の粉・雪・落ち葉・雨・霧をループ可能な 3DGS `.ply` 連番として生成します。`vork_render.py` の `plys: [stage_ply, char_ply, vfx_ply]` にそのまま渡すだけで、キャラの前後で奥行き遮蔽が効いた空間エフェクトを合成できます。

```powershell
& "C:\Users\chiro\anaconda3\envs\PyTorch\python.exe" `
  "D:\gs-modelflows\skills\gs-vfx\scripts\generate_vfx_ply.py" `
  --effects fireflies embers `
  --out-dir "<out_vfx_dir>" `
  --frames 24 --fps 12 --count 85
```

---

### ⑥ 動画サムネ・キャラ紹介カード自動生成（`gs-poster`）
ファイル: `D:\gs-modelflows\skills\gs-poster\scripts\render_poster.py`

`vork` のカラー＋16-bit 深度マップから、被写界深度ボケ・リムグロー・グラデーション幕・日本語タイポグラフィを自動合成し、16:9 動画サムネイル（`--layout thumbnail`, `1280×720`）または 3:4 キャラ紹介カード（`--layout card`, `1024×1360`）を 1 発生成します。

```powershell
& "C:\Users\chiro\anaconda3\envs\PyTorch\python.exe" `
  "D:\gs-modelflows\skills\gs-poster\scripts\render_poster.py" `
  --ply "<char.ply>" --extra-plys "<vfx_0006.ply>" `
  --layout thumbnail --genre fantasy --title "旅のフード少女" --subtitle "夕暮れの森を抜けて" --tag "EPISODE 01" `
  --out "<thumbnail.png>"
```

---

## 5. 推奨パイプライン（動画スクリプトからの呼び出し順）

```text
台本・カット JSON（Claude 側）
  ├─ 1. アセット解決（v1/ または v1_prop/ のパス取得）
  ├─ 2. [任意] pose_from_video.py でモーション PLY 連番生成（別プロセス）
  ├─ 3. relight_ply.py でカット光源に合わせたリライト PLY 生成（キャッシュ利用）
  ├─ 4. vork_render.py で透過 PNG / 背景付きフレームを一括レンダリング（別プロセス）
  └─ 5. 既存の動画合成・音声同期・ffmpeg エンコードへ合流
```
