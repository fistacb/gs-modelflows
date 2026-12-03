---
name: gs-to-mesh
description: >-
  Convert a 3D Gaussian Splatting (3DGS) .ply model into a watertight surface mesh and
  3D-printable unified .stl / .glb asset via 3D Gaussian density field evaluation,
  morphological solid volume filling, marching cubes, Blender voxel remesh union,
  optional miniature base attachment, manifold/Z=0 validation, and 6-view clay QA.
---

# 3DGS to Watertight Mesh & Unified STL Pipeline

## 目的
ポーズ適用済み（または静止）の 3D ガウシアンスプラット（`.ply`）から、**1 連結・非多様体エッジ 0・底面 Z=0 の水密（watertight）メッシュ**を抽出し、3D プリント向けの一体 `.stl` または 3D ゲーム向けの `.glb` として出力・検証する。

---

## 標準フロー（キャラクター非依存）

> **重要（3D プリント／単色クレイ向けの入力分岐）**:
> `gs-modeling` で制作したキャラクターを 3D プリントや単色メッシュ化する場合は、Stage 4 で可動目用に眼窩を彫り込んだ `05_rig/v1/master.ply` ではなく、**眼窩彫り込み前の `03_body/body.ply`** に `rig_skeleton.json` でポーズを適用した `.ply` を入力に使うこと。これにより、単色クレイ時に眼窩が骸骨状の穴や睨みスリットとして露出するのを防ぎ、未塗装フィギュア原型のような自然な顔プロポーションを保てる。

1. **サーフェス抽出（推奨：`extract_vork_tsdf_mesh.py` ／ 従来：`extract_density_mesh.py`）**
   - **`vork` 多視点 16-bit 深度 TSDF Fusion（推奨・高精細＆印刷向け滑らか仕上げ）**：
     - `vork` で周囲 36 視点の 16-bit レイトレース深度＋透過マスクを一括撮影（約 2.5 秒）し、GPU 上で 3D TSDF 統合＋未観測内部ソリッド閉塞＋ガウシアン平滑化（既定 `sigma=0.95`）＋体積保持 Taubin スムージング（既定 `iters=10`）を実行。
     - 従来の密度場方式より顔（眉・目・鼻）・枝角・鎧レリーフ・刃がシャープに出つつ、腰布や表面の不要なブツブツを滑らかに整理した `.glb` ＆ Blender 受け渡し用 Z-up `.obj` を約 30 秒で出力する。
   - **従来のガウシアン密度場抽出（`extract_density_mesh.py`、`vork` 不在時）**：
     - 低不透明度のハロー・浮遊ノイズを除外（既定 `opacity >= 0.20`）し、薄すぎるサーフェルを最小スケール（既定 `0.0016`）でわずかに肉付けしてサンプリングの隙間を塞ぐ。
     - 3D ボクセルグリッド（既定 `420` 分割）上で**異方性ガウシアン共分散（回転クォータニオン＋3軸スケール）**による正確な楕円体マハラノビス距離で密度場を評価する（`GS_COMFYUI_DIR` が指定されていれば ComfyUI の GPU `_splat_density` を使用し、未指定時は PyTorch ネイティブの異方性密度計算を使用）。※等方球近似はサーフェルがポップコーン状に膨らむ原因になるため使用しない。
     - **凹部保護ソリッド充填（`fill_volume`）**: 6 近傍の 3D モルフォロジー閉処理（既定 `closing=2`）→ 純粋な `binary_fill_holes` → 最大連結成分抽出で中実ボリュームを生成。※従来の 3 軸スキャンライン充填はフード奥や前髪・マント内側などの凹空間を誤って埋めてしまうため既定 OFF（必要時のみ `--scanline-fill`）。
     - 最小限の段差取りガウシアン平滑化（既定 `sigma=0.55`）後、Marching Cubes（`level=0.50`）でメッシュを抽出し `.npz`（＋任意で `.obj`）へ保存する。

2. **Blender ボクセルリメッシュ・エッジ保存バイラテラル法線ノイズ除去・水密 STL 出力（`assemble_watertight_stl.py`）**
   - 人物メッシュ（`--body-npz` / `--body-obj`）と、任意のプロップ（`--extra-mesh`）および円形台座（`--add-base`）を処理し、Blender の `REMESH` モディファイア（`VOXEL`, 人物目安 `voxel_size=0.00175〜0.0024`）で水密化する。
   - **武器・持ち物がある場合の分離リメッシュ原則（握り癒着防止）**: キャラ本体と武器（槍・剣など）を `Join` してから 1 回のボクセルリメッシュにかけると、手の指と武器の柄の隙間が溶けて塊に癒着する。武器持ちポーズでは**キャラ本体（`voxel ~0.00175`）と武器（`voxel ~0.00145`）を別々に密度場抽出・別々にボクセルリメッシュ＆平滑化**し、それぞれ `nonmanifold_edges == 0`・1 連結を確認してから同一座標・同一実寸スケールで STL / GLB 書き出しする（スライサーが非癒着のまま正常に処理できる）。
   - **浮遊ゴミ除去＆水密チェック**: 連結成分解析で極小の浮遊片を削除し、三角化＋法線再計算を行い、**非多様体エッジ（`nonmanifold_edges == 0`）** を検証する。
   - **エッジ保存バイラテラル法線フィルタリング（`bilateral_normal_denoise`）**:
     - 標準の強い平滑化（`--bilateral-iters 18 --bilateral-vert-iters 12`）は細かい鎧・顔ディテールを溶かしやすく、逆に弱すぎる設定（`iters 4 / closing 1`）は 3DGS スプラットの粒々によるざらつきが残る。**細密キャラ／フィギュア原型では `closing 2 / smooth-sigma ~0.50` ＋ `bilateral_normal_denoise(n_normal_iters=8..10, sigma_r=0.42..0.43, n_vert_iters=5..6)` を推奨**する。
   - **底面接地＆実寸スケール**: 底面をわずかに平坦クリップして `Z = 0` に接地させ、`--base-diameter-mm`（例：ミニチュア 1 インチ規格 `25.4 mm`）または `--target-height-mm` に合わせてスケーリングし、`.stl`（＋任意で `.glb`）と検証 JSON レポートを出力する。

3. **印刷適性の定量 QA（`check_print_mesh_qa.py`）＆ 6 方向クレイ比較 QA**
   - `check_print_mesh_qa.py --mesh <file.glb|obj> --target-height-mm 120 --nozzle-mm 0.4 --min-wall-mm 0.8` で以下 3 項目を必ず数値検証する：
     1. **穴・ピンホール検査**：`boundary_edges == 0`, `nonmanifold_edges == 0`, `micro_pinhole_pct`
     2. **細すぎるパーツ検査**：0.4mm ノズル基準（`min_wall_mm = 0.8mm`）を下回る薄肉率と高さ帯（頭部・胴体・脚部）
     3. **ディテール保持検査**：顔帯域の法線コントラストで `OVER_SMOOTHED`（溶けすぎ）／`CRISP_OK`／`NOISY` を判定
   - あわせて Cycles / `vork` / Blender Workbench クレイで多方向およびバストアップをレンダリングし、元の 3DGS スプラットと輪郭・ポーズ・握り境界・接地・表面の滑らかさを比較確認する。

---

## 実行コマンド例

### Step 1（推奨）: `vork` 36 視点 16-bit 深度 TSDF 抽出（`.glb` ＋ Blender 用 Z-up `.obj`）

```bash
python skills/gs-to-mesh/scripts/extract_vork_tsdf_mesh.py \
  --ply work/my-char/posed.ply \
  --out-dir work/my-char/mesh_tsdf \
  --grid-res 320 \
  --tsdf-sigma 0.35 \
  --taubin-iters 2
```

### Step 1（従来・密度場）: 3DGS `.ply` → 密度場サーフェスメッシュ（`.npz` / `.obj`）

```bash
python skills/gs-to-mesh/scripts/extract_density_mesh.py \
  --ply work/my-char/posed.ply \
  --out work/my-char/body_mesh.npz \
  --out-obj work/my-char/body_mesh.obj \
  --threshold 0.38 \
  --closing 3 \
  --grid-res 380
```

### Step 2: Blender 一体化・台座付与・水密 STL 出力＆6方向 QA

```bash
blender -b --python skills/gs-to-mesh/scripts/assemble_watertight_stl.py -- \
  --body-npz work/my-char/body_mesh.npz \
  --out-stl work/my-char/model_25p4mm.stl \
  --out-glb work/my-char/model_25p4mm.glb \
  --add-base \
  --base-diameter-mm 25.4 \
  --voxel-size 0.0032 \
  --render-qa-dir work/my-char/qa_mesh
```

---

## ゲーム用軽量ローポリ `.glb` 変換（`build_game_lowpoly_glb.py`）

3DGS `.ply`（キャラクターまたは静的プロップ）から、リアルタイム 3D ゲーム（Unity / Godot / Unreal / Three.js 等）ですぐに使える **約 10k 三角形＋ベイク済み Albedo / Normal マップ＋（任意で）測地線スキニング付きリグ `.glb`** を 1 コマンドで自動生成する。

### 処理パイプライン
1. **高精細 TSDF 抽出**: `extract_vork_tsdf_mesh.py` で Z-up 高密度メッシュを抽出（既存の `--tsdf-obj` を渡せばスキップして高速化可能）。
2. **頂点カラー転写**: 3DGS `.ply` から kNN 逆距離×不透明度加重で高密度メッシュへ色を転写（`highpoly_colored.ply`）。
3. **Blender 自動処理**:
   - **体積保持スムージング → デシメーション**: `CORRECTIVE_SMOOTH` + 軽量 `SMOOTH` で微小な粒ノイズを除去してから `--target-tris`（既定 `10000`）へ `DECIMATE` + `TRIANGULATE` し、シルエットに三角形を集中配分。
   - **Smart UV 展開 & 2 パス穴なし Albedo / Normal ベイク**: Pass 1（自己頂点カラーベイクでレイキャスト黒穴をゼロ化）→ Pass 2（高密度→低密度レイキャスト投影）＋接空間 Normal マップを `--tex-res`（既定 `1024`）で書き出し、GLB へパック。
   - **測地線スキニング（`--skeleton-json` 指定時のみ）**: `rig_skeleton.json` から Armature を構築し、低ポリメッシュのエッジグラフ上の Dijkstra 測地線距離で top-4 スキンウェイトを計算（腕とスカートのウェイト漏れゼロ）。`--skeleton-json` 省略時は静的プロップ用ローポリ `.glb`（`*_lowpoly_static.glb`）として出力。

### 実行コマンド例

```bash
# リグ付きキャラクター（10k tris / 1024px テクスチャ / 測地線スキニング）
python skills/gs-to-mesh/scripts/build_game_lowpoly_glb.py \
  --ply work/my-char/05_rig/v1/master.ply \
  --skeleton-json work/my-char/05_rig/v1/rig_skeleton.json \
  --out-dir work/my-char/lowpoly_glb \
  --target-tris 10000 \
  --tex-res 1024

# 静的プロップ（--skeleton-json 省略、既存 TSDF OBJ 再利用）
python skills/gs-to-mesh/scripts/build_game_lowpoly_glb.py \
  --ply work/my-prop/v1_prop/prop.ply \
  --tsdf-obj work/my-prop/tsdf_high/prop_vork_tsdf_zup.obj \
  --out-dir work/my-prop/lowpoly_glb \
  --target-tris 8000 \
  --tex-res 1024
```

- `--blender-bin`: 未指定時は Windows の Blender 5.2 / 5.1 / 既設バージョンおよび `PATH` を自動検出。
- 出力物: `<name>_lowpoly_rigged.glb`（または `<name>_lowpoly_static.glb`）、`<name>_albedo_<res>.png`、`<name>_normal_<res>.png`、`lowpoly_stats.json`。

---

## キャラクター固有設定と再利用処理の分離ルール

- **再利用する処理（本スキル）**: 密度場評価、ボリューム充填、Marching Cubes、ボクセル結合、浮遊片除去、水密・底面 `Z=0`・外寸検証、6 方向クレイ撮影。
- **キャラクター固有の設定（作業フォルダ側で指定）**: 入力 `.ply` パス、ポーズ・武器などの追加メッシュ（`--extra-mesh`）、台座の有無・径（`--base-diameter-mm`）や目標身長（`--target-height-mm`）、座標系変換（`--coord-preset blender|raw_to_blender`）。

---

## 検証チェックリスト（出力レポート JSON）
- `nonmanifold_edges == 0`（完全な閉じた水密メッシュ）
- `components_after_cleanup == 1`（1 連結の一体モデル）
- `min_z_mm == 0.0`（プリントベッドへ確実に接地）
- `overall_dimensions_mm` が目標サイズと一致していること
- **FDM 薄肉チェック（`fdm_check`）**: `--fdm-nozzle-mm 0.4`（既定）で局所肉厚を自動計測。`pct_below_1_nozzle`（1 ノズル未満の印刷不能ヒゲ・極細トゲ）が高い場合は、`extract_density_mesh.py` に `--min-opacity 0.28 --opening 1` を指定して極細もじゃもじゃを自動除去し、必要に応じて出力サイズ拡大または `--voxel-size` を少し大きくして肉厚を確保する。
- 6 方向／8 方向クレイ比較で主要な輪郭・ポーズ・腕や武器の接続が崩れていないこと
