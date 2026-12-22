---
name: gs-to-sprite
description: >-
  Convert rigged or static 3D Gaussian Splatting (3DGS) assets into game-ready 2D / HD-2D
  transparent sprite sheets (.png), animated .gif files, and optional diorama previews using
  dual-background difference matting, telephoto/top-down cameras, tinted 1px outlines, and
  unified flicker-free palettes.
---

# 3DGS to 2D / HD-2D Game Sprite Pipeline

## 目的
リギング済み 3DGS（`anim.json`）または静止 3DGS（`.ply`）から、**多視点で絵柄が一貫したゲーム用透過スプライトシート（PNG）および透過アニメーション GIF** を自動生成する。

---

## 解像度ガイドライン（頭身に応じた選定）

| キャラクター頭身 | 推奨キャンバスサイズ | 想定ジャンル・見え方 |
| :--- | :--- | :--- |
| **2〜3 頭身（ちび・デフォルメ）** | `64×64` 〜 `80×80` px | クラシック HD-2D RPG（オクトパストラベラー系） |
| **4〜5 頭身（中頭身）** | `112×112` 〜 `144×144` px | 高精細クォータービュー RPG / SRPG |
| **6〜8 頭身（高頭身・リアル寄り）** | `160×160` 〜 `224×224` px | ハイレゾ HD-2D / 2D アクション RPG / 格闘ゲーム風（目元や小物が潰れない） |

---

## 核心テクニック（品質を担保する 4 原則）

1. **黒・白 2 パス差分マッティング（フリンジゼロの完全透過）**
   - 3DGS は半透明スプラットの集合体であるため、単色クロマキーでは輪郭に白・黒のフリンジが残る。
   - 同一カメラ・同一ポーズで `#000000` と `#ffffff` の 2 枚を Spark GPU で描画し、`alpha = 1 - mean(I_white - I_black)`, `rgb = I_black / alpha` で数学的に厳密な RGBA を復元する。
2. **望遠＋やや俯瞰カメラ（HD-2D パース）**
   - `fov = 10°〜12°`（望遠で平行投影に近い歪みのない見え方）、`pitch = 10°〜15°`（見下ろし感）を標準とする。
3. **共通バウンディングボックス＋足元接地＋色付き 1px アウトライン**
   - 全方向・全フレームの共通バウンディングボックスでクロップし、足元を下端から一定マージンに揃える。
   - ドット絵らしいパキッとした二値アルファの上から、隣接ピクセル色を暗くした **暖色系ダーク 1px アウトライン** を自動付与する（真っ黒より 3D 背景に自然に馴染む）。
4. **明部優先の統一パレット減色（チラつき防止）**
   - 全フレーム・全方向で 1 つの共通パレットを生成することで、フレーム間の色チラつきを防ぐ。
   - 暗い衣装の面積が大きいモデルでも顔・肌・白シャツ・金属ハイライトがくすまないよう、高輝度ピクセルに重みを付けてパレットを割り当てる。
5. **深度マップ ＆ 法線マップ同時出力（`--export-maps`：リアルタイム 2D 光源・Z 合成対応）**
   - スプラットの 3D 座標を色エンコードした 1 パスを追加描画し、通常スプライトと 1 ピクセルもズレない **カメラ空間深度マップ（`spritesheet_<size>px_depth.png`）**・**ビュー空間法線マップ（`spritesheet_<size>px_normal.png`）**・`maps_meta_<size>px.json`・および動的ランタン光源テスト GIF（`sprite_relight_demo_<size>px.gif`）を一括出力する。
6. **深度・法線連動アートテーマスタイル（`--style <theme>` / `scripts/sprite_styles.py`）**
   - `vork` の 1 パス同時出力（RGBA ＋ 16-bit 深度、自動で `depth` チャンネル有効化＆`medianBlur` ノイズ除去）を活かし、同一 3DGS から以下のアートスタイルへ全フレーム一貫して変換できる（高精細出力時は `--render-res 1024 --size 256`〜`512` 推奨）：
     - `hd2d`（既定）: 暖色 1px アウトライン＋統一パレットの HD-2D ドット絵
     - `papercut`: 白いステッカー枠なし・色味ごとの薄い色画用紙／和紙を 3DGS 深度順に 1 枚ずつ貼り重ねる貼り絵・切り絵風（紙パーツごとに異なる繊維方向＋紙厚影）
     - `paper_theater`: パーツ単位 5 層カード積層の **3D シャドーボックス／ペーパーシアター風**（小パーツ吸収で目・口の飛び出しゼロ、右下側面に 3〜4px のクリーム厚紙断面ウォール＋濃いスペーサー落ち影）
     - `paper_relief`: アイボリー厚紙 9 層の等高線レリーフ＋高彩度赤差し色のレーザーカット紙彫刻風
     - `shadow_puppet`: 漆黒シルエット＋高彩度パーツのステンドグラス透過発光＋月光リムライトの影絵風（`papercut` や `stained_glass` の背後に少しずらして重ねる 2 層演出も有効）
     - `sumie`: 抜きの美しい和紙の白＋ノイズ除去した滑らかな筆致の墨線＋鮮やかな朱（赤）アクセントの水墨画・絵巻風
     - `stained_glass`: 鉛線区切り＋宝石のように透過発光するステンドグラス風
     - `watercolor`: 柔らかな水彩ウォッシュ＋温かなセピア線＋水彩紙の絵本風
     - `cyber_neon`: ダークホログラム＋法線連動シアン／マゼンタ発光＋スキャンラインのサイバーネオン風
   - **ジオラマ／シャドーボックス合成の視線誘導ルール**: 背景の遠景・中景プロップにまで強い白い厚紙断面を入れると視線が散る。**遠景＝断面ゼロの淡いシルエット紙、中景＝柔らかい `papercut`＋広い余白、主役＆最前景＝くっきりした `paper_theater` の厚紙断面＆スペーサー落ち影** と階層化することで主役が一発で浮かび上がる。また、大容量 GIF は共通パレット（96〜128 色、`optimize=True`）で 1〜2 MB 台へ軽量化できる。

---

## 実行コマンド例

### リギング済み 3DGS（`v1/` パッケージ）から `vork` で爆速 4 方向歩き＋法線・深度マップ生成（推奨）

```bash
python skills/gs-to-sprite/scripts/render_hd2d_sprites.py \
  --char-v1 work/hood-01/05_rig/v1 \
  --out-dir work/hood-01/sprites_vork \
  --backend vork \
  --num-frames 12 \
  --size 128 \
  --directions front:0,diag:40,side:90,back:180 \
  --export-maps \
  --scene-preview
```
- `vork` バックエンド時は **1 パス透過 RGBA ＋ 16-bit 深度マップ同時出力**（白・黒・位置の 3 パス不要、48 フレーム＋全マップ＋3 種 GIF が約 9 秒で完了）。

### リギング済み 3DGS（`anim.json`）から Spark で 4 方向歩きスプライトを生成

```bash
python skills/gs-to-sprite/scripts/render_hd2d_sprites.py \
  --anim-json path/to/anim.json \
  --spark-dir renderer/spark_demo \
  --out-dir work/my-char/sprites \
  --frame-prefix loco- \
  --num-frames 12 \
  --size 160 \
  --directions front:0,diag:40,side:90,back:180 \
  --scene-preview
```

### 静止 3DGS（`.ply`）から 8 方向ターンテーブル・スプライトを生成

```bash
python skills/gs-to-sprite/scripts/render_hd2d_sprites.py \
  --ply work/my-prop/model.ply \
  --spark-dir renderer/spark_demo \
  --out-dir work/my-prop/sprites \
  --size 128 \
  --directions d000:0,d045:45,d090:90,d135:135,d180:180,d225:225,d270:270,d315:315
```

### リギング済み 3DGS（`v1/`）から武器アタッチ＋複数アクションアニメーション・スプライトを一括生成（`render_action_sprites.py`）

待機・歩行・走行・攻撃・射撃・連射・回避・ジャンプ射撃・スキル・勝利などのゲーム用アクションを、**武器プロップ剛体アタッチ（`--prop`）**＋**3DGS パーティクル VFX（`--vfx`）** 付きで一括出力する：

```bash
python skills/gs-to-sprite/scripts/render_action_sprites.py \
  --char-v1 work/sakura-archer-01/05_rig/v1 \
  --out-dir work/sakura-archer-01/sprites/action_animations \
  --actions idle,walk,run,shoot,rapid_fire,dodge,jump_shoot,skill_flower_storm,victory \
  --prop hand_L:work/sakura-archer-01/sprites/bow_prop/bow_norm.ply:height=0.68:yaw=90 \
  --facing right \
  --num-frames 8 \
  --size 128 \
  --vfx
```
- 矢と花びらの既定色は桜色。`--vfx-color 66ccff` のように 6 桁 RGB で変更する。
- 利用可能プリセット: `idle`, `walk`, `run`, `attack`, `shoot`, `rapid_fire`, `dodge`, `jump_shoot`, `skill_flower_storm`, `victory`
- 出力: マスター透過スプライトシート（`actions_spritesheet_<size>px.png`）、アクション別透過 GIF（`gif/*.gif`）、同時再生グリッドショーケース GIF（`all_actions_showcase_<size>px.gif`）、一覧確認シート（`actions_overview_sheet.png`）。

### 歩行モーション確認のチェックポイント
- **ムーンウォーク防止**: 接地脚が後ろへ蹴り出し、遊脚が膝を曲げて前へ振り出されているか確認する（位相が逆の場合は `--reverse-frames` を指定）。
- **背景スクロール整合**: キャラが画面左向きなら背景は右へ、右向きなら左へスクロールさせる。
- **目元・シルエット確認**: 生成される `comparison_sheet.png` の顔ズーム枠で、目・アクセサリー・足元が潰れていないか確認し、必要なら `--size` を上げる。

---

## スプライトスタッキング自動変換（`scripts/build_sprite_stack.py`）

3DGS の `.ply`（キャラ `v1/master.ply` またはプロップ `v1_prop/prop.ply`）を **Z 軸で水平輪切り（スライスシート `.png` ＋ メタ情報 `.json`）** に自動変換し、360° 回転や輪切り系ギミック演出の GIF・オフライン HTML5 ビューワーまで 1 コマンドで生成できます。

### 使い分けの目安（画質・負荷）
| プリセット (`--mode`) | 解像度 / 層数 | 向いている用途 |
| :--- | :--- | :--- |
| `pixel`（既定） | `48×48` × 約 30〜52 層 | **純 2D / Vanilla JS / GameMaker** 向けの軽量 360° 回転・小物・宝箱・建物・乗り物（VRAM 約 0.3 MB） |
| `anime` | `144×144` × 約 96〜130 層 | **アニメ絵ライク**（セル調カラー＋2px 滑らか輪郭線）での変身・斬撃真っ二つ・召喚演出 |
| `ultrahd` | `256×256` × 約 230 層 | **PV / 覚醒変身演出** など、瞳や装飾のディテールまでくっきり見せたい高精細スライス用途 |

> **設計ガイド**: 常時激しく動くキャラを 3D エンジン上で軽量に動かすなら `gs-to-mesh` の 10k ローポリ `.glb` の方が低負荷です。スプライトスタッキングは **「3D エンジンなしの純 2D 環境」** や **「真っ二つ斬撃 (`slice_cut`)・下からのテレポート召喚 (`teleport`)・トポロジー不問の 360° 変身 (`morph`)」** といったスライス固有の決め打ち演出に使うのが最も効果的です。

### 実行例

```bash
# 1. 小物（宝箱）を 48px 軽量ドット絵スタック化 ＋ 真っ二つ演出 GIF ＋ 単体 HTML5 ビューワー
python skills/gs-to-sprite/scripts/build_sprite_stack.py \
  --ply path/to/v1_prop/prop.ply \
  --out-dir work/my-prop/stack_pixel \
  --mode pixel --effect slice_cut --export-html

# 2. キャラを 144px アニメ調スタック化し、別キャラへ 360° 魔法変身 GIF を生成
python skills/gs-to-sprite/scripts/build_sprite_stack.py \
  --ply path/to/rose/v1/master.ply \
  --morph-ply path/to/sakura/v1/master.ply \
  --out-dir work/rose/stack_morph \
  --mode anime --effect morph --frames 36
```

