# `rig_plan.json` の作り方

[synthetic_rig.json](synthetic_rig.json) は合成テストの全キー例。**値を実案件に流用しない**。パスは `rig_plan.json` 基準。

## トップレベル

- `source_ply_hash`（任意・推奨）: 入力 `final.ply` の SHA-256。指定時は一致を検証。
- `center_x`: 本体中心線の正面ピクセル X（左右の脚・腕の部位バリア基準）。
- `joints`: 主要関節の正面2D座標 `[x, y]`（奥行き Z は剛体パーツを除いた本体点群の近傍中央値から自動算出。明示 `[x, y, z]` も可）。
  - 必須キー: `pelvis`, `chest`, `neck`, `head`, `shoulder_R`, `elbow_R`, `shoulder_L`, `elbow_L`, `hip_R`, `knee_R`, `hip_L`, `knee_L`（`R` = 画像左、`L` = 画像右）。
- `regions`（任意）: 本体部位バリアの境界微調整（`head_y`, `arm_y_range`, `arm_x_R`, `arm_x_L`, `leg_y`）。手袋と腰リボン等が密着している場合は、`select_parts.py --segment seeds.json --out-dir ids/`（CIE Lab 色差＋3D距離グラフカット分割）で作った排他IDファイル `arm_ids_R` / `arm_ids_L`（または斜め2Dポリゴン `arm_poly_R` / `arm_poly_L`）を指定する。
- `backing_patches`（任意）: 単視点生成で空洞になりやすいエプロン裏・太もも付け根の裏打ち曲面パッチ（`[{name, bone, center, radii, rgb, pitch}]`）。脚を踏み出しても空洞による破れを防ぐ。

## `parts`（多層ケージ＆4接合タイプ）

パーツごとのリスト。各要素に以下を指定する：

- `name`: パーツ識別名（例：`back_tube`, `front_apron`, `ribbon_R`）
- `ids`: パーツ点番号の `.npy` / `.json` / `.txt` パス文字列または整数配列（`select_parts.py --out` 推奨）
- `parent`: 親ボーン名（例：`chest`, `pelvis`, `head`）
- `mode`: 接合タイプ（4種類）
  - `draped`（まとっている：服・エプロン・スカート）— 親外周の曲面ケージとして滑らかに追従し、脚など内部パーツの突き抜けを逃がす。`hinge_y` と `blend_span`（任意）で腰からの追従カーブを調整。`resurface: true` を指定すると、元の不規則な点群からフーリエ円筒閉曲面 `r(θ, y)` を自動フィットし、継ぎ目・隙間のない密な異方性布地スプラット面として再適用する。
  - `slung`（かけている：かばん・背中チューブ・ネックレス）— 親との最近接点を支点（アンカー）とした**完全剛体 OBB ケージ**（`weight=1.0`, 変形・歪みゼロ）。
  - `cinched`（まとめられている：結び目・ベルト・垂れリボン）— 親との最近接点（結び目）にピン留めし、先端へ滑らかに減衰する揺れチェーン骨を自動配置。
  - `rooted`（生えている：髪・毛束・尻尾）— 親に最近接の根元を `1.0` 固定し、先端に向かって自由度が増すチェーン骨を自動配置。`max_tip_weight`（既定 `0.65`）で揺れ幅を制御。
- 実行時に各パーツの幾何診断（接触率・細長さ・厚み・推奨モード）を `cages.json` に自動記録する。

## `eyes`（任意：3層サーフェス可動アイ＆肌色薄い瞼）

省略時は可動アイを生成せず体リグのみ構築。指定時は顔前面の局所2次曲面 $z(x, y)$ に沿って3層を生成する：

- `face_box`: `[x0, y0, x1, y1]` 顔面フィット範囲（正面ピクセル）
- `skin_sample_box`: `[x0, y0, x1, y1]` 閉じ瞼用の素の肌色サンプリング範囲（チークを避け鼻筋・内頬を推奨）
- `lash_rgb`: まつげラインの RGB（0〜1、既定 `[0.28, 0.17, 0.15]`）
- `lid_offset`: 瞼の法線オフセット（px、既定 `1.35` — 虹彩より手前・前髪より奥）
- `items`: 左右の目リスト（`name`: `"eye_R"` / `"eye_L"`, `open_center`, `open_radii`, `iris_center`, `iris_radii`, `img_offset` または自動探索、`sclera_rgb`）

## `qa`（任意）

- `size`: ポーズQAタイル一辺（偶数、既定 `320`）
- `eye_size`: 目QAタイル一辺（既定 `256`）
- `skip_qa`: `true` でレンダリングを省略し `v1/` 出力のみ実行
