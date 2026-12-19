[English](README.md) | 日本語

# gs-modelflows

イラストや三面図から **3D Gaussian Splatting（3DGS）** モデルを作るためのスキル集です。Antigravity、Claude Code、OpenAI Codex で利用できます。
新規制作には、**人型なら [gs-character-modeling](skills/gs-character-modeling/SKILL.md)、マスコットなら [gs-mascot-modeling](skills/gs-mascot-modeling/SKILL.md)** を推奨します。どちらも CPU でモデルを生成できます。

[人型とマスコットの作例](#人型とマスコットの作例)

<p align="center">
  <img src="docs/assets/showcase/29_rose_lowpoly_weapon_battle.gif" width="720" alt="同一 3DGS キャラから展開した HD-2D スプライトと 10k リグ付きローポリ GLB の同期比較" />
</p>

## 推奨スキルの選び方

| 作りたいもの | 推奨スキル | 主な出力 |
| --- | --- | --- |
| 髪や衣装、小物を別々に調整したい人型キャラクター | [gs-character-modeling](skills/gs-character-modeling/SKILL.md) | 静的モデル `static.ply` と部品表 `parts.json` |
| ぬいぐるみや動物など、シンプルな形のマスコット | [gs-mascot-modeling](skills/gs-mascot-modeling/SKILL.md) | 静的・リグ付き PLY、プレビュー、検査レポート |

エージェントに画像を添付し、作りたいものに合わせて次のどちらかを送ってください。

> `skills/gs-character-modeling/SKILL.md` に従い、添付画像の人型キャラクターを静的な3DGSモデルにしてください。正面の印象を優先し、正面・側面・背面から確認してください。

> `skills/gs-mascot-modeling/SKILL.md` に従い、添付画像のマスコットを3DGSで制作してください。多方向のシルエットとリグの動きを確認してください。

エージェントが原画を読み取り、部品の断面や配色を設計 JSON にまとめます。生成スクリプトは各断面の幅と奥行きを補間し、表面に小さな3Dガウスを重ねて配置します。人型では身体・髪・衣装を部品ごとに管理でき、マスコットでは楕円体も使えます。

### CPUで試す

Python 3.10 以上の仮想環境で、リポジトリ直下から必要な方だけ実行してください。出力先には毎回新しいフォルダを指定します。

**人型**　[設計 JSON の書き方と最小例](skills/gs-character-modeling/references/workflow.md) を参考に `design.json` を用意します。

```bash
python -m pip install numpy scipy pillow
python skills/gs-character-modeling/scripts/character_layers.py design.json work/human-01
python skills/gs-character-modeling/scripts/character_audit.py work/human-01
```

**マスコット**　同梱の洋梨のサンプルで試せます。

```bash
python -m pip install -r skills/gs-mascot-modeling/requirements.txt
python skills/gs-mascot-modeling/scripts/mascot.py build skills/gs-mascot-modeling/examples/pear.json work/pear-01
```

### GPUを使う工程

| 工程 | 実行環境 |
| --- | --- |
| 人型の生成・検査、マスコットの生成・検査と専用スプライト出力 | CPU で実行可能。CUDA、IDOL、ComfyUI、Spark の導入は不要です。 |
| Spark による WebGL 描画 | 通常は GPU を使用。`SPARK_SOFTWARE=1` でソフトウェア描画に切り替えられます。 |
| IDOL による画像からの初期形状推定 | 本リポジトリの手順では CUDA 対応 PyTorch を使用します。 |
| メッシュ化 | 密度抽出に CUDA を利用できます。 |

画像解析用の AI モデルも手元で動かす場合は、そのモデルの動作環境が別途必要です。

[ブラウザで既存モデルを動かす（WebGL デモ）](https://fistacb.github.io/gs-modelflows/demo/)

### 別の選択肢　IDOL で初期形状を推定する場合
正面の透過 PNG からローカル IDOL SDK で初期形状を推定する場合は `gs-modeling-v3` を使います。その実行結果から `gs-rig-v3` でリグ付き `v1/` を作成できます。[IDOL の導入手順](docs/SETUP.ja.md#4a-ローカル-idol-sdk)を参照してください。

```bash
# 1. パッケージ導入 & 環境確認（flow_readiness.gs-modeling-v3 / gs-rig-v3 が true であることを確認）
pip install -e ".[all]"
python check_env.py

# 2. 正面透過 PNG -> 静的 3DGS PLY（ローカル IDOL SDK・ComfyUI 不要）
python skills/gs-modeling-v3/scripts/run.py front_rgba.png work/my-char/run01

# 3. 計測ベースのリギング -> 下流スキル互換の v1/ パッケージ出力
python skills/gs-rig-v3/scripts/run_rig.py work/my-char/run01 work/my-char/rig01 --plan work/my-char/rig_plan.json --auto-repair
```

<details>
<summary>その他のスキルを見る</summary>

1. **3DGS モデリング v3（`gs-modeling-v3`）** — ローカルの `speridlabs/idol` による新規 3DGS 生成、外縁黒線の自動ソフト化、体幹の自動垂直起こし（`auto_upright`）、承認済み真横画（`side_image`）からの厚み復元・密度維持ブリッジ、`face_dome` ＋ `side_face_profile`（真横輪郭合わせ）、体積保存シアーによる `head_neck_align`（首〜頭姿勢補正）。
2. **3DGS 多層ケージリギング v3（`gs-rig-v3`）** — 正面計測ボーン、4 接合タイプ多層ケージ（`draped` / `slung` / `rooted` / `cinched`）、部位バリア＆脚クロス防止ガード付き Harmonic DQS 自動修復、RGB NCC 位置合わせ＆3D実肌色再塗装による 3 層サーフェス可動目・動的口（`mouth_open`）、剛体パーツの表示切替（`hide_parts`）、既存下流スキル互換の `v1/` パッケージ出力。
3. **静的プロップ量産 ＆ 共通 3DGS ランタイム（`gs-modeling`）** — 静的プロップ／地形アセットの一括生成（`mode: static_prop` → `v1_prop/`）と、下流スキルが参照する共通ユーティリティ（`vork_render.py` / `ply_io.py` / `splat_ops.py`）を提供。※旧キャラ制作フロー（`gs-modeling-v2` / `3dgs-hybrid-doll-pipeline`）は v3 へ統合し廃止済み。
4. **2D / HD-2D ゲームスプライト＆アートスタイル変換（`gs-to-sprite`）** — `vork` 1 パス透過描画（または黒白 2 パス差分マッティング）、深度・法線マップ同時出力、色付き 1px アウトライン、統一パレット減色、**深度連携の 8 種アートテーマ**（`--style paper_theater`, `papercut`, `sumie`, `shadow_puppet`, `stained_glass`, `watercolor`, `cyber_neon`, `paper_relief`）。
5. **水密メッシュ・3D プリント STL ＆ ゲーム用 10k リグ付きローポリ GLB（`gs-to-mesh`）** — **（a）3D プリント向け**：高解像度 `vork` 16-bit 深度 TSDF 統合または密度場抽出、Exact Boolean 台座合体（`attach_miniature_base.py`）、FDM 3 項目印刷適性 QA（`check_print_mesh_qa.py`）；**（b）3D ゲーム向け**：`build_game_lowpoly_glb.py` による約 10,000 tris リグ付き `.glb` 変換（2 パス 1024px Albedo＋Normal ベイク＆メッシュ表面ジオデシック距離スキニング）。
6. **立体ステージ ＆ 水彩分離合成（`gs-stage`）** — 多層 3D フレーム・差し替え可能テーマ・独立プロップ・真の 3D 立体交差ウォークスルーに加え、2 パス深度連携のクリア水彩ポスト処理（`watercolor_post.py`）を提供。
7. **画像・動画からのポーズ＆モーション転写（`gs-pose-from-ref`）** — 参考写真 1 枚や動画から 17 関節を抽出し、リグ済み `v1/` キャラへ転写（`--to-sprite` でそのまま HD-2D スプライト化）。
8. **3DGS リライト ＆ ワールド 3D 光源（`gs-relight`）** — 再学習なしで `realistic` / `anime` リライト（`relight_ply.py`）に加え、キャラ＆ステージ統一の 3D ボクセル太陽光シャドウレイマーチ・点光源・移動波法線による水面反射＆きらめき（`world_lighting.py`）を提供。
9. **3DGS 空間エフェクト生成（`gs-vfx`）** — 蛍・火の粉・落ち葉・雪・雨・霧をループ可能な 3DGS `.ply` 連番で生成し、`vork` 上で 3D 奥行き遮蔽＋光学ブルーム合成。
10. **深度ボケ付きサムネ＆キャラ紹介カード（`gs-poster`）** — `vork` 16-bit 深度マップによる被写界深度ボケ＋ジャンル別 OFL フォント（`Cinzel` / `しっぽり明朝`）で 16:9 サムネ＆ 3:4 キャラカードを自動生成。
11. **空間環境音＆足音自動生成（`gs-audio`）** — 純 Python＋任意 CC0 サンプルのハイブリッド 48 kHz ステレオ WAV 生成（風・焚き火・雨・川・洞窟＋材質別歩行軌跡・左右パン・距離減衰・リバーブ）。
12. **カメラ角度別の作画補正（`gs-view-correct`）** — 元のリグやモーションを変えずに、`v1/` の歩行スプライト出力でカメラの水平角ごとに骨の回転を加える。[設定と使用例](skills/gs-view-correct/SKILL.md)。

</details>

---

## 人型とマスコットの作例

### 部品を重ねて作る人型モデル

**Fleur** は身体に衣装や髪を重ねる過程、**Rowan** はフードとケープを含む完成形を8方向から確認した例です。

<img src="docs/assets/modeling/fleur-layers.png" width="680" alt="Fleur の身体から衣装と髪を重ねた完成形までの5段階" />

<img src="docs/assets/modeling/rowan-views.png" width="680" alt="Rowan のフード、ケープ、ブーツを8方向から確認" />

### マスコット

ピンクのサメは横から見たヒレと尾の形を確認できます。下の3つのループはスプライトサイズでの動作テストです。

<img src="docs/assets/modeling/shark-views.png" width="576" alt="ピンクのサメの8方向図" />

| ピンクのサメ | ウサギ | 洋梨 |
| :---: | :---: | :---: |
| <img src="docs/assets/modeling/shark.gif" width="152" alt="サメの動作" /> | <img src="docs/assets/modeling/rabbit.gif" width="152" alt="ウサギの動作" /> | <img src="docs/assets/modeling/pear.gif" width="152" alt="洋梨の動作" /> |

### モーションと照明のテスト

以下は造形後にリグや動き、演出を追加した作例です。静的モデルの生成とは別の工程です。

| Rowan　脚と裾の接触 | Sumi　大筆で「火」を描く動作 |
| :---: | :---: |
| <img src="docs/assets/modeling/rowan-hem.gif" width="210" alt="脚の動きに合わせて裾が持ち上がる様子" /> | <img src="docs/assets/modeling/sumi-fire.gif" width="298" alt="大筆の軌跡に沿って火の文字が現れる様子" /> |

- [Rowan の風テスト](docs/assets/modeling/rowan-wind.png) — 風を受けたケープとスカートを3方向から比較。
- [月光と提灯](docs/assets/modeling/ninja-lantern.gif)（GIF・6.61秒）— 忍者の移動に合わせて、月光・提灯・敵の光が衣装に映る様子。
- [影討ち](docs/assets/modeling/ninja-shadow.gif)（GIF・5.10秒）— 投げ針で提灯を壊し、暗がりを抜けて背後から斬り込む一連の動作。

---

## 目次

- [人型とマスコットの作例](#人型とマスコットの作例)
- [推奨スキルの選び方](#推奨スキルの選び方)
- [CPUで試す](#cpuで試す)
- [GPUを使う工程](#gpuを使う工程)

- [ショーケース：1 枚の 2D 画像 → リグ付き 3DGS → 8 方向 HD-2D スプライト](#ショーケース1-枚の-2d-画像--リグ付き-3dgs--8-方向-hd-2d-スプライト)
  - [表情・リグ・全身モーション QA（`gs-modeling`）](#表情リグ全身モーション-qags-modeling)
  - [8 方向 HD-2D ゲームスプライト ＆ アニメーション GIF（`gs-to-sprite`）](#8-方向-hd-2d-ゲームスプライト--アニメーション-gifgs-to-sprite)
  - [深度マップ ＆ 法線マップによる 2D リアルタイム光源（`--export-maps`）](#深度マップ--法線マップによる-2d-リアルタイム光源--export-maps)
  - [フィギュア向けポージング ＆ 3D プリント用水密メッシュ（`gs-to-mesh`）](#フィギュア向けポージング--3d-プリント用水密メッシュgs-to-mesh)
  - [ゲーム用 10k リグ付きローポリ GLB ＆ 武器バトルモーション（`gs-to-mesh`）](#ゲーム用-10k-リグ付きローポリ-glb--武器バトルモーションgs-to-mesh)
  - [1 枚のプロップシート → 32 点一括 3DGS 量産（`gs-modeling`）](#1-枚のプロップシート--32-点一括-3dgs-量産gs-modeling-mode-static_prop)
  - [立体マップフレーム × テーマ差し替え × リアルタイム 3D ライティング（`gs-stage`）](#立体マップフレーム--テーマ差し替え--リアルタイム-3d-ライティングgs-stage)
  - [アセット活用例：全 5 カット 3DGS ショートムービー](#アセット活用例全-5-カット-3dgs-ショートムービーgs-modeling--gs-stage)
  - [動画モーション転写 → リグ付き 3DGS ＆ HD-2D スプライト（`gs-pose-from-ref`）](#動画モーション転写--リグ付き-3dgs--hd-2d-スプライトgs-pose-from-ref)
  - [アニメリライト × 3DGS 空間 VFX × 深度ボケ付きポスター](#アニメリライト--3dgs-空間-vfx--深度ボケ付きポスターgs-relight--gs-vfx--gs-poster)
  - [8 アクション戦闘スプライト ＆ 3 人パーティ HD-2D バトル](#8-アクション戦闘スプライト--3-人パーティ-hd-2d-バトルgs-modeling--gs-to-sprite--gs-stage)
  - [アートスタイル着せ替え・ペーパーシアター＆3D シャドーボックス（`gs-to-sprite --style`）](#アートスタイル着せ替えペーパーシアター3d-シャドーボックスgs-to-sprite---style)
    - [オリジナルのゲーム用テーマを追加する方法（`sprite_styles.py`）](#オリジナルのゲーム用テーマを追加する方法sprite_stylespy)
  - [3DGS → スプライトスタッキング ＆ 2D→3D ポータル扉くぐり（`build_sprite_stack.py`）](#3dgs--スプライトスタッキング--2d3d-ポータル扉くぐりbuild_sprite_stackpy)
  - [空間環境音＆足音の自動合成（`gs-audio`）](#空間環境音足音の自動合成gs-audio)
  - [エージェントへの指示例（使い方イメージ）](#エージェントへの指示例使い方イメージ)
- [Architecture](#architecture)
- [Quick Start](#quick-start)
- [3 つのフロー概要](#3-つのフロー概要)
- [License](#license)

---

## ショーケース：1 枚の 2D 画像 → リグ付き 3DGS → 8 方向 HD-2D スプライト

> 以下は旧 v1 フロー（`gs-modeling`）で制作した作例です。新規制作は[推奨スキルの選び方](#推奨スキルの選び方)を参照してください。

**正面の 2D キャラクター画像 1 枚**からリグ付き 3DGS モデルを構築し、そのまま `gs-to-sprite` へ渡して多方向で絵柄が一貫した HD-2D ゲームスプライト＆透過 GIF を出力する一連の作例です。

| 1. 入力（2D デザイン画 1 枚） | 2. リグ付き 3DGS（`gs-modeling`・360° 8 方向） |
| :---: | :---: |
| <img src="docs/assets/showcase/01_input_design.jpg" height="220" alt="入力 2D キャラクターデザイン" /> | <img src="docs/assets/showcase/02_rigged_3dgs_turntable.jpg" height="220" alt="リグ付き 3DGS 360度ターンテーブル" /> |

### 表情・リグ・全身モーション QA（`gs-modeling`）
瞬き・ウインク・視線追従・首振り ±18°・あいうえお口パク・腕上げ／手振り・歩行／走行／ジャンプを Spark GPU で約 12 秒で一括レンダリング：

<p align="center">
  <img src="docs/assets/showcase/03_qa_motion_sheet.jpg" width="760" alt="12 パネル表情・全身モーション QA シート" />
</p>

### 8 方向 HD-2D ゲームスプライト ＆ アニメーション GIF（`gs-to-sprite`）
リグ済み `anim.json` から黒白 2 パス完全透過マッティング・暖色ダーク 1px 縁取り・統一パレット減色で直接出力（`80×80 px`・48 色・`pitch 14°` 望遠俯瞰カメラ）：

| 8 方向円周てくてく歩行 GIF（HD-2D 80px・3 倍拡大） | HD-2D ジオラマ背景プレビュー（`--scene-preview`） |
| :---: | :---: |
| <img src="docs/assets/showcase/06_hd2d_circle_walk_8dir.gif" height="250" alt="8 方向 HD-2D 円周歩行 GIF" /> | <img src="docs/assets/showcase/05_hd2d_scene_preview_80px.gif" height="250" alt="HD-2D ジオラマ背景プレビュー GIF" /> |

<details>
<summary>8 方向 × 8 フレーム透過スプライトシート全体を見る（<code>spritesheet_80px.png</code>）</summary>
<p align="center">
  <img src="docs/assets/showcase/04_spritesheet_hd2d_8dir_80px.png" width="640" alt="8 方向 × 8 フレーム HD-2D スプライトシート" />
</p>
</details>

### 深度マップ ＆ 法線マップによる 2D リアルタイム光源（`--export-maps`）
`--export-maps` を指定すると、通常スプライトと **1 ピクセルもズレないカメラ空間深度マップ＆ビュー空間法線マップ** を同時出力します。ゲーム側では 2D スプライト 3 枚だけで、焚き火や手持ちランタンによるリアルタイム 3D 陰影・逆光リムライト・落ち影・背景プロップとの 2.5D 前後ソートがそのまま動きます：

<p align="center">
  <img src="docs/assets/showcase/09_maps_albedo_depth_normal.png" width="760" alt="1ピクセル一致の Albedo / Depth / Normal スプライトマップ" />
</p>

| 夜の焚き火リアルタイム光源（8 方向・2D マップのみ） | ランタン探索デモ（3DGS 背景オブジェクト＋宝箱観察） |
| :---: | :---: |
| <img src="docs/assets/showcase/07_campfire_relight_8dir.gif" height="230" alt="夜の焚き火 8方向リアルタイム光源デモ GIF" /> | <img src="docs/assets/showcase/08_chest_explore_relight.gif" height="230" alt="ランタンで宝箱の周りを探索するデモ GIF" /> |

### フィギュア向けポージング ＆ 3D プリント用水密メッシュ（`gs-to-mesh`）
同じ Harmonic DQS スケルトンを使って任意の立ちポーズ＋3DGS 小物（ランタン掲げ・首傾げ・自然なスタンス広げ・両足 `Z=0` 接地）を付け、**異方性ガウシアン密度場 → 凹部保護ソリッド充填 → Blender 32 mm 台座結合 → エッジ保存バイラテラル法線ノイズ除去 → FDM 薄肉自動監査**を通して、**1 連結・非多様体エッジ 0 の 3D プリント用 `.stl` / `.glb`** へ変換します：

<p align="center">
  <img src="docs/assets/showcase/10_posed_lantern_3dgs.jpg" width="760" alt="ランタンを掲げた探索ポーズの 3DGS（4方向プレビュー）" />
</p>

<p align="center">
  <img src="docs/assets/showcase/11_watertight_stl_clay_8view.jpg" width="760" alt="バイラテラル法線フィルタリング適用済み 32mm ミニチュア STL の 8方向クレイ QA" />
</p>

- **出力検証結果（`hood01_lantern_32mm_fdm.stl`）**: `nonmanifold_edges = 0` · `components = 1` · `min_z = 0.0 mm` · 外寸 `32.0 × 31.9 × 44.2 mm` · FDM `0.4 mm` ノズル肉厚監査（`p05 = 0.45 mm` / 中央値 `1.47 mm` / 1 ノズル未満 `2.8%`）

### ゲーム用 10k リグ付きローポリ GLB ＆ 武器バトルモーション（`gs-to-mesh`）
**3D プリント**では法線マップを使えないため高解像度 TSDF メッシュが最適ですが、**3D ゲーム（Unity / Godot / Unreal / Three.js）** では軽量ポリゴン＋ベイク済み PBR テクスチャ＋リグが必要です。`build_game_lowpoly_glb.py` を使うと、リグ済み `v1/` 3DGS キャラを 1 コマンドで **約 10,000 tris のリグ付き `.glb`（約 2.6〜3.5 MB）** へ変換できます（以下 3 体の作例で確認）：
- **2 パス穴対策テクスチャベイク（1024px）**: 低ポリ自身の頂点カラーを先に UV へ焼き込み、その上から高ポリ→低ポリの Albedo ＆ タンジェント空間 Normal を重ねベイク（`use_clear=False`）することで、細い髪束やリボンのレイミス黒抜けを抑えています（作例 3 体で確認）。
- **メッシュ表面ジオデシック距離スキニング（21〜22 ボーン）**: ユークリッド距離ではなく **メッシュ表面に沿った Dijkstra 最短経路距離** でスキニングウェイトを割り当てることで、腕を大きく振り上げてもスカートやマントの引きつれを抑えています。
- **手足ジョイント中心補正**: `clamp_shoulder_half_width` / `snap_leg_joint_y_center` により肩・股関節・膝・足首をメッシュ断面の中心へ配置し、`skeleton_audit_front_side.png` で前後・側面からボーン重なりを監査します。

以下は同一の 3DGS キャラ 3 体（`rose-knight-01`, `sakura-archer-01`, `snowdrop-02`）について、**左：HD-2D バトルスプライト（`gs-to-sprite`）** と **右：10k リグ付きローポリ 3D モデル＋専用武器（`gs-to-mesh`）** のフレーム同期比較です：

<p align="center">
  <img src="docs/assets/showcase/29_rose_lowpoly_weapon_battle.gif" width="720" alt="ローズナイト：HD-2D スプライト vs 10k ローポリ 3D 剣スラッシュ比較 GIF" />
</p>
<p align="center">
  <img src="docs/assets/showcase/30_sakura_lowpoly_weapon_battle.gif" width="720" alt="サクラアーチャー：HD-2D スプライト vs 10k ローポリ 3D 弓矢射撃比較 GIF" />
</p>
<p align="center">
  <img src="docs/assets/showcase/31_snowdrop_lowpoly_weapon_battle.gif" width="720" alt="スノードロップ：HD-2D スプライト vs 10k ローポリ 3D 氷晶杖ビーム比較 GIF" />
</p>

<details>
<summary>3 キャラ 10k ローポリ武器バトル キーフレーム QA シート ＆ CLI 実行例を見る</summary>
<p align="center">
  <img src="docs/assets/showcase/32_trio_lowpoly_weapon_qa.jpg" width="760" alt="ローズナイト・サクラアーチャー・スノードロップ 10k ローポリ武器バトル キーフレーム一覧" />
</p>

```bash
# リグ済み v1/ 3DGS キャラをゲーム用 10,000 tris リグ付き .glb へ一括変換
python skills/gs-to-mesh/scripts/build_game_lowpoly_glb.py \
  --char-v1 path/to/v1 \
  --out-dir work/my-char/lowpoly_10k \
  --target-tris 10000 --tex-size 1024 --grid-res 280
```
</details>

### 1 枚のプロップシート → 32 点一括 3DGS 量産（`gs-modeling` `mode: static_prop`）
黒背景・白背景・透過背景に複数の小道具を並べた 1 枚絵から、`batch_static_props.py` で**隣のプロップ混入なしの自動マスク分割 → ComfyUI / TripoSplat 連続生成（8GB VRAM 向け自動監視＆予防再起動つき）→ 正立 Z-up・実寸スケール・底面 `Z=0` ピボット・`meta.json` 付き `v1_prop/` 一括凍結 → Spark 3DGS 一覧コンタクトシート出力**まで一気に量産できます：

<p align="center">
  <img src="docs/assets/showcase/12_forest_pack_32_3dgs.jpg" width="760" alt="1 枚のプロップシートから一括生成した森の 3DGS 小道具 32 点セット" />
</p>

### 立体マップフレーム × テーマ差し替え × リアルタイム 3D ライティング（`gs-stage`）
マップアートワークを **フレーム（多層 3D スパン・階段・高架橋・プロップ配置・光源）**・**テーマ（参考画像からの自動パレット抽出、`irregular_ruin` / `crisp_brick` / `ashlar_cut` 石積み切替、`moss_amount`、`floor_wall_contrast`）**・**独立スプラット（`v1_prop/` ＋ リグ済み `v1/`）** に分離。真の 3D A\*（`(ix, iy, span_idx)`）による高架下→石段→石橋の立体交差歩行に加え、1 枚の Position+Normal マップから **昼／夕方の 3D 平行太陽光シャドウマップ**（太陽高度による影の長さ変化・キャラの動的落ち影・橋下での日陰入り）と **夜間のリアルタイム 3D リライティング**（スラブ遮蔽付き手持ちランタン＋深度遮蔽付き 3D 移動ホタル点光源）を同一 3D フレーム上で切り替えられます：

> **[▶ ブラウザで触れるリアルタイム WebGL2 デモを開く（PC・スマホ対応）](https://fistacb.github.io/gs-modelflows/demo/)** — `WASD`・タップ・バーチャルスティックで 2 層ステージを自由に歩き回り、`T` キー（またはボタン）で **森 ↔ 砂漠** をリアルタイム切替、時間帯スライダーで太陽の落ち影と夜のホタル光源を 60fps で動かせます！

<p align="center">
  <img src="docs/assets/showcase/14_stage_3d_crossing_walk.gif" width="760" alt="同一 3D フレーム 2x2 ウォークスルー比較（上段：森 朝／夜ホタル、下段：砂漠 夕方／夜ホタル）" />
</p>

<details>
<summary>同一 2 層 3D フレームでのテーマ差し替え静止画比較（森 <code>irregular_ruin</code> vs 砂漠 <code>crisp_brick</code>）</summary>
<p align="center">
  <img src="docs/assets/showcase/13_stage_ruins_4view.jpg" width="760" alt="同一 2 層 3D フレームに森テーマと砂漠テーマを適用した比較" />
</p>
</details>

### アセット活用例：全 5 カット 3DGS ショートムービー（`gs-modeling` ＋ `gs-stage`）
本パイプラインで作ったアセット群 — リグ済みキャラ `hood-01`（まばたき・視線・Harmonic DQS 演技）、アンティーク真鍮ケージ `cage-01`（`v1_prop/`）の中で羽ばたくプロシージャルな白い光るちょうちょ、2 層苔むした森の遺跡（`gs-stage`）— を組み合わせ、**1.5× SSAA（1920×1080 → 720p 縮小）・オーロラ方式クリーンリライティング・石アーチ奥の暖色光源・12 匹の 3D 移動ホタル**で撮影した 16.5 秒のショートムービーです：

> **[▶ 720p / 24fps 高精細フル版をブラウザで再生する（GitHub Pages）](https://fistacb.github.io/gs-modelflows/demo/movie.html)**

<p align="center">
  <a href="https://fistacb.github.io/gs-modelflows/demo/movie.html">
    <img src="docs/assets/showcase/15_short_movie_midnight_arch.gif" width="680" alt="全5カット 3DGS ショートムービー『夜の石アーチの向こう』プレビュー" />
  </a>
</p>

<details>
<summary>全 5 カット HD ダイジェスト静止画を見る（<code>15_short_movie_midnight_arch_5cuts.jpg</code>）</summary>
<p align="center">
  <img src="docs/assets/showcase/15_short_movie_midnight_arch_5cuts.jpg" width="760" alt="全5カット HD ダイジェスト静止画" />
</p>
</details>

### 動画モーション転写 → リグ付き 3DGS ＆ HD-2D スプライト（`gs-pose-from-ref`）
参考写真 1 枚や動画から COCO 17 関節を自動抽出し、無ねじれ 3D FK＋Bilateral 色対応 Harmonic DQS スキニング（マント・スカート保護対応）で `hood-01` へモーション転写。`--to-sprite` を付ければそのまま透過 HD-2D スプライト＆ GIF まで 1 コマンドで出力できます：

| 参考動画 → リグ済み `hood-01` 3DGS 転写（`pose_from_video.py`） | モーションから直接出力した 128px HD-2D スプライト（`--to-sprite`） |
| :---: | :---: |
| <img src="docs/assets/showcase/16_pose_from_video_hood01.gif" height="240" alt="参考動画の動きをリグ済み hood-01 3DGS へ転写した比較 GIF" /> | <img src="docs/assets/showcase/17_pose_to_sprite_hood01_128px.gif" height="240" alt="動画モーションから自動出力した 128px 透過 HD-2D スプライト GIF" /> |

### アニメリライト × 3DGS 空間 VFX × 深度ボケ付きポスター（`gs-relight` + `gs-vfx` + `gs-poster`）
再学習なしで夕暮れセル調リライト（`gs-relight --style anime`）を行い、純 Python 生成の落ち葉＆蛍 3DGS パーティクル（`gs-vfx`）を真の 3D 奥行き遮蔽で合成。さらに `vork` の 16-bit 深度マップによる被写界深度ボケと OFL フォント（`Cinzel` ＋ `しっぽり明朝`）で、16:9 動画サムネイル＆ 3:4 キャラ紹介カードを自動生成できます：

| 夕暮れアニメリライト ＋ 落ち葉・蛍 3DGS VFX（`gs-relight` + `gs-vfx`） | 3:4 キャラ紹介カード（`gs-poster --layout card`） |
| :---: | :---: |
| <img src="docs/assets/showcase/20_hood01_relight_vfx.gif" height="320" alt="hood-01 夕暮れアニメリライト＋落ち葉・蛍 3DGS VFX GIF" /> | <img src="docs/assets/showcase/19_hood01_poster_card.jpg" height="320" alt="hood-01 3:4 ファンタジー キャラ紹介カード" /> |

<p align="center">
  <img src="docs/assets/showcase/18_hood01_poster_thumbnail.jpg" width="760" alt="hood-01 16:9 深度ボケ動画サムネイル（しっぽり明朝＋Cinzel）" />
</p>

### 8 アクション戦闘スプライト ＆ 3 人パーティ HD-2D バトル（`gs-modeling` ＋ `gs-to-sprite` ＋ `gs-stage`）
複数のリグ済み `v1/` キャラ（`rose-knight-01`, `sakura-archer-01`, `snowdrop-02`）に 3DGS 武器・エフェクト（薔薇の棘の剣・花びら・魔法弾）を持たせ、3DGS ステージ上でボス（`fox-wing-01`）と戦うシーンを 100% ローカル 3DGS 素材のみで構築できます：

| 8 アクション戦闘セット（3DGS 剣＆薔薇 VFX 付き） | 100% 3DGS 3 人パーティ HD-2D バトル |
| :---: | :---: |
| <img src="docs/assets/showcase/22_action_showcase_8actions.gif" height="250" alt="3DGS 剣と薔薇 VFX 付きの 8 アクション HD-2D スプライト一覧 GIF" /> | <img src="docs/assets/showcase/21_party_battle_hd2d.gif" height="250" alt="100% 3DGS 素材で組んだ 3 人パーティ HD-2D バトル GIF" /> |

### アートスタイル着せ替え・ペーパーシアター＆3D シャドーボックス（`gs-to-sprite --style`）
`vork` が RGBA と同時に **16-bit 深度マップ** を出力するため、同じ 3DGS キャラ・モーション・プロップを使い回したまま、再学習ゼロで `--style` によりゲーム全体の画風を丸ごと着せ替えられます：

<p align="center">
  <img src="docs/assets/showcase/23_sprite_styles_6themes.png" width="760" alt="同一 3DGS から変換した 6 種アートスタイル比較（貼り絵・影絵・水墨画・ステンドグラス・水彩・サイバーネオン）" />
</p>

| ペーパーシアター風ジオラマ（`paper_theater` ＋ `papercut`） | 水墨画絵巻スクロール（`sumie`） |
| :---: | :---: |
| <img src="docs/assets/showcase/24_diorama_paper_theater_clean.gif" height="225" alt="断面エッジと視認性を制御したペーパーシアター風 3DGS ジオラマ GIF" /> | <img src="docs/assets/showcase/25_diorama_sumie_scroll.gif" height="225" alt="水墨画絵巻スクロール ジオラマ GIF" /> |

主役キャラと手前プロップに **`paper_theater`**（パーツ別 5 層厚紙・クリーム断面・フォームスペーサー影／目や口などの小パーツは親パーツへ自動吸収して飛び出しを防止）を、中景ステージに柔らかい **`papercut`**（貼り絵）を割り当てる視覚ヒエラルキーにより、各キャラ固有のテーマカラー＆ステージで **7 層 3D シャドーボックス** を量産できます：

<p align="center">
  <img src="docs/assets/showcase/26_shadowbox_4chars_gallery.jpg" width="760" alt="決めポーズ付き 4 キャラのテーマ別 7 層 3D シャドーボックス一覧（ローズナイト・サクラアーチャー・スノードロップ・探偵）" />
</p>

| 4 キャラ 立体パララックス・シャドーボックス GIF | ローズナイト 剣スラッシュ 7 層シャドーボックス |
| :---: | :---: |
| <img src="docs/assets/showcase/27_shadowbox_4chars_reel.gif" height="260" alt="ポーズ付き 4 キャラの立体パララックス シャドーボックス連続再生 GIF" /> | <img src="docs/assets/showcase/28_shadowbox_rose_slash.gif" height="260" alt="ローズナイト 剣スラッシュ 7 層シャドーボックス GIF" /> |

#### オリジナルのゲーム用テーマを追加する方法（`sprite_styles.py`）
アートシェーダーはすべて `skills/gs-to-sprite/scripts/sprite_styles.py` の 1 ファイルに集約されています。木版画・油絵・クレイアニメ・ゲームボーイ 4 階調など、自分のゲーム専用スタイルも **3 ステップ** で追加して全キャラ・全プロップへ一括適用できます：

1. **`skills/gs-to-sprite/scripts/sprite_styles.py` にスタイル関数を 1 つ追加**（入力：`rgb: float32[H,W,3]`, `alpha: float32[H,W]`, `depth: float32[H,W] | None`, `seed: int` → 出力：`RGBA` の `PIL.Image`）：
   ```python
   def style_my_woodblock(rgb, alpha, depth=None, seed=0):
       # rgb: 0..255 float32, alpha: 0..1 float32, depth: 0..1（1 = カメラ最手前）
       ...
       return Image.fromarray(out_rgba, mode="RGBA")
   ```
2. **同ファイル内の `AVAILABLE_STYLES` にテーマ名を追加**し、`apply_sprite_style()` の分岐へ 1 行登録。
3. **CLI から `--style` を指定して即実行**（`--style != hd2d` のときは `vork` の 16-bit 深度マップが自動で有効になります）：
   ```bash
   python skills/gs-to-sprite/scripts/render_hd2d_sprites.py \
     --char-v1 path/to/v1 --out-dir work/my-char/woodblock \
     --backend vork --style my_woodblock --size 256 --render-res 512
   ```

### 3DGS → スプライトスタッキング ＆ 2D→3D ポータル扉くぐり（`build_sprite_stack.py`）
`skills/gs-to-sprite/scripts/build_sprite_stack.py` を使うと、任意の 3DGS `.ply` を Z 軸で自動水平輪切りにし、**スプライトスタッキング用スライスシート**（純 JS / 2D エンジン向け軽量 `pixel` 48px・滑らかなセル調 `anime` 144px・超高精細 `ultrahd` 256px）と、**トポロジー不問の 360° 魔法変身・真っ二つ斬撃・テレポート召喚・オフライン HTML5 ビューワー（`--export-html`）** を 1 コマンドで生成できます：

| 144px アニメ調 360° 魔法変身（`--effect morph`） | 10k 3D 剣スラッシュ × スタッキングキノコ真っ二つ |
| :---: | :---: |
| <img src="docs/assets/showcase/34_anime_stack_morph.gif" height="240" alt="144px アニメ調スプライトスタッキングの 360度魔法変身 GIF（ローズ→サクラ→スノードロップ）" /> | <img src="docs/assets/showcase/35_rose_slash_mushroom_cut.gif" height="240" alt="10k 3D ローズナイトの剣スラッシュで 144px スタッキング赤キノコが真っ二つに斬れる GIF" /> |

さらに同一キャラを 2D ドット絵と 10k リグ付き 3D `.glb` の両方で扱えるため、**扉をくぐった境界で半分 2D／半分 3D に変化し、抜けた瞬間に広角 27mm の 3D カメラへ回り込む演出** もシームレスに組めます：

<p align="center">
  <img src="docs/assets/showcase/33_portal_2d_to_3d_orbit.gif" width="680" alt="ポータル扉をくぐって 2D ドット絵世界から広角 27mm の 3D 世界へカメラが回り込む演出 GIF" />
</p>

<details>
<summary>CLI 実行例：3DGS → スプライトスタッキング変換 ＆ HTML5 ビューワー出力</summary>

```bash
# 48px 軽量ドット絵スタック ＋ 真っ二つ演出 GIF ＋ 単体 HTML5 ビューワー（WebGL 不要）
python skills/gs-to-sprite/scripts/build_sprite_stack.py \
  --ply path/to/v1_prop/prop.ply \
  --out-dir work/my-prop/stack_pixel \
  --mode pixel --effect slice_cut --export-html

# 144px アニメ調スタック ＋ 別キャラへの 360° 魔法変身 GIF
python skills/gs-to-sprite/scripts/build_sprite_stack.py \
  --ply path/to/rose/v1/master.ply \
  --morph-ply path/to/sakura/v1/master.ply \
  --out-dir work/rose/stack_morph \
  --mode anime --effect morph --frames 36
```
</details>

### 空間環境音＆足音の自動合成（`gs-audio`）
シーン JSON（`wind`, `campfire`, `rain`, `river`, `cave_drone`, `room_tone` ＋ 石畳・木橋・砂利・草むら・水たまりの歩行軌跡）から、ステレオ定位・距離減衰・空間リバーブ付きの 48 kHz ステレオ WAV を自動合成します（任意で CC0 ワンショット素材フォルダとのハイブリッド差し替えにも対応）。

### エージェントへの指示例（使い方イメージ）
**Antigravity** / **Claude Code** / **Codex** にスキルを導入した状態で、2D 画像を添付して自然言語で依頼するだけで実行できます：

- **1 枚の画像からリグ付き 3DGS キャラを作る（現行 v3：`gs-modeling-v3` → `gs-rig-v3`）**:
  > *「この正面画（＋真横画）から `gs-modeling-v3` で静的 3DGS を作って輪郭と顔を計測補正し、そのまま `gs-rig-v3` で可動目・口・剛体ケージ付きの `v1/` リグパッケージと QA 動画まで作って」*
- **8 方向 HD-2D 歩行スプライト＆ GIF を出す（`gs-to-sprite`）**:
  > *「`gs-to-sprite` で 8 方向の 80px・48 色の HD-2D 歩行スプライトと、`--scene-preview` 付きの GIF を作って」*
- **ポーズを付けて 3D プリント用 STL を作る（`gs-to-mesh`）**:
  > *「ランタンを掲げて周囲を見渡すフィギュアポーズを付けて、`gs-to-mesh` で 32mm 台座付きの FDM 向け水密 STL（`--opening 1 --fdm-nozzle-mm 0.4`）と 8 方向クレイ QA を出力して」*
- **リグ済み 3DGS キャラをゲーム用 10k ローポリ GLB に変換する（`gs-to-mesh`）**:
  > *「この `v1/` キャラを `build_game_lowpoly_glb.py` で 10,000 tris のゲーム用リグ付き `.glb`（2 パス 1024px Albedo＋Normal ベイク＆ジオデシックスキニング）に変換して、動作確認 GIF を出して」*
- **画質・テイストの出し分け例**:
  - レトロ RPG 風：`--size 64 --colors 32 --num-frames 4`
  - クラシック HD-2D 風：`--size 80 --colors 48 --pitch 14 --fov 11 --scene-preview`
  - 高精細 ARPG / アクション風：`--size 160 --colors 128 --pitch 0 --no-outline`
- **今後のモーション拡張（Kimodo 等との連携）**: `v1/rig_skeleton.json` → `anim.json` → `gs-to-sprite` が疎結合に分離されているため、Kimodo などのモーション生成モデルや BVH/SMPL リターゲットを挟むだけで、攻撃・詠唱・待機・ダンス等の 8 方向 HD-2D スプライトをキャラの絵柄を崩さず自動量産できます。

---

## Architecture

```text
gs-modelflows/
├── AGENTS.md                   # Codex / 汎用エージェント向け指示書
├── CLAUDE.md                   # Claude Code 向け指示書
├── install_skills.py           # リポジトリ内スキル同期 & Antigravity / Claude / Codex へのグローバル配置
├── shared/                     # 共通 Python コア（PLY I/O, Harmonic DQS, プロシージャル口, 設定ローダー）
├── renderer/spark_demo/        # ヘッドレス three.js + Spark GPU SplatSkinning レンダラー
├── skills/                     # スキル本体（Single Source of Truth）
│   ├── gs-character-modeling/  # 【推奨】人型の積層モデリング（CPU）
│   ├── gs-mascot-modeling/     # 【推奨】マスコットのモデリング（CPU）
│   ├── gs-modeling-v3/         # 正面画から IDOL で初期形状を推定
│   ├── gs-rig-v3/              # IDOL の実行結果からリグ付き v1/ を作成
│   ├── gs-modeling/            # 静的プロップ量産 (v1_prop/)・共通ユーティリティ (vork_render.py / ply_io.py)
│   ├── gs-stage/               # 多層 3D ステージフレーム × テーマ × 3D ウォークスルー × 水彩分離合成
│   ├── gs-to-sprite/           # 3DGS → 2D / HD-2D スプライト・GIF・深度/法線マップ
│   ├── gs-to-mesh/             # 3DGS → 高解像度 vork TSDF / 密度場メッシュ → STL・10k GLB・印刷 QA
│   ├── gs-relight/             # 再学習なし 3DGS リライト & 3D ボクセル太陽光/水面反射 (world_lighting.py)
│   ├── gs-pose-from-ref/       # 単画像・動画からの 3DGS ポーズ＆モーション転写
│   ├── gs-vfx/                 # 3DGS 空間パーティクル＆天候エフェクト（.ply 連番）
│   ├── gs-poster/              # 16-bit 深度ボケ 16:9 サムネ＆ 3:4 キャラ紹介カード
│   ├── gs-audio/               # プロシージャル＋ハイブリッド空間環境音＆足音 WAV 生成
│   └── gs-view-correct/        # カメラ水平角ごとのローカル関節オフセット作画補正
├── .agents/skills/             # Codex / Agent Skills 対応ホストによる自動検出用
├── .claude/skills/             # Claude Code による自動検出用
└── .agent/skills/              # Antigravity による自動検出用
```

---

## Quick Start

### 1. IDOL・Spark 用のセットアップ

推奨の2スキルでモデルを生成する場合は、[CPUで試す](#cpuで試す)を参照してください。

手順の詳細は [docs/SETUP.ja.md](docs/SETUP.ja.md)（英語版: [docs/SETUP.md](docs/SETUP.md)）を参照してください（**v3 用ローカル IDOL SDK の導入条件は [4a](docs/SETUP.ja.md#4a-ローカル-idol-sdk)**、旧 v1 / 静的プロップ用 ComfyUI は [4b](docs/SETUP.ja.md#4b-ローカル-comfyui任意旧-v1-フロー--静的プロップ--triposplat-用)）。

```bash
pip install -e ".[all]"
cd renderer/spark_demo && npm install && npm run sync-vendor
cd ../..
python check_env.py
```

任意の環境変数（利用可能な場合は既定値で自動検出されます）：

| 環境変数 | 用途 | 既定値 |
| :--- | :--- | :--- |
| `GS_IDOL_PYTHON` | IDOL 使用時の設定。`speridlabs/idol-sdk` を入れた Python 実行ファイルのパス | 現在の Python |
| `HF_HOME` | Hugging Face モデルキャッシュの保存先（オフライン時は `HF_HUB_OFFLINE=1`） | Hugging Face 既定 |
| `GS_COMFYUI_DIR` | ローカル ComfyUI リポジトリのルート（旧 v1 / `_splat_density` 高速化用） | *（未設定時は PyTorch フォールバックを使用）* |
| `GS_COMFYUI_URL` | ローカル ComfyUI の API エンドポイント（旧 v1 用） | `http://127.0.0.1:8188` |
| `GS_BLENDER_BIN` | Blender CLI 実行ファイルのパス（`>= 4.2` / `5.x`） | `blender` |
| `GS_SPARK_DIR` | `renderer/spark_demo` のパス（グローバルスキル利用時に推奨） | 自動検出 |
| `SPARK_CHROME` | ヘッドレス WebGL 用 Chrome / Chromium 実行ファイルのパス | 自動検出 |
| `SPARK_SOFTWARE` | `1` を指定すると SwiftShader によるソフトウェア WebGL を強制 | `0` |

> **プラットフォームと言語に関する補足**:
> - 主に **Windows 11（NVIDIA GPU）** で動作確認しています。macOS / Linux でもクロスプラットフォーム向け WebGL フラグで動作します（`SPARK_SOFTWARE=1` のフォールバックも利用可能）。
> - トップレベルのドキュメントは英語（`README.md`, `AGENTS.md`, `docs/SETUP.md`）と日本語（`README.ja.md`, `docs/SETUP.ja.md`）の両方を用意しており、各 `SKILL.md` の詳細手順は日本語で記述されています（対応する各コーディングエージェントからそのまま読み込めます）。

### 2. Antigravity / Claude Code / Codex での利用

- **プロジェクト単位で利用（設定不要）**: `git clone` して Antigravity / Claude Code / Codex で `gs-modelflows` を開くだけで、`.agent/skills/`・`.claude/skills/`・`.agents/skills/` が自動的に認識されます。
- **グローバルにインストール（別ワークスペースからも利用）**:

```bash
# 登録済みのスキルを全対応エージェントへ配置
python install_skills.py --target all

# 特定のエージェントのみ配置
python install_skills.py --target claude
python install_skills.py --target codex
python install_skills.py --target antigravity
```

---

## 3 つのフロー概要

以下は IDOL を使う場合と、スプライト・メッシュへの変換例です。人型とマスコットの制作は[推奨スキルの選び方](#推奨スキルの選び方)から始めてください。

### Flow 1: `gs-modeling-v3` → `gs-rig-v3`（正面画 → 静的 PLY → リグ付き `v1/`）
```bash
# 1. ローカル IDOL SDK で新規 3DGS 生成（外縁黒線ソフト化＋固定カメラ QA）
python skills/gs-modeling-v3/scripts/run.py front_rgba.png work/my-char/run01

# 2. （任意）承認済み真横画による厚み・顔断面・首姿勢の計測補正
python skills/gs-modeling-v3/scripts/run.py work/my-char/run01 work/my-char/pass01 --refine --config measures.json

# 3. 4接合多層ケージ＋3層可動目口＋自動修復で下流互換の v1/ パッケージを構築
python skills/gs-rig-v3/scripts/run_rig.py work/my-char/pass01 work/my-char/rig01 --plan rig_plan.json --auto-repair
```

### Flow 2: `gs-to-sprite`（`v1/` → 2D / HD-2D スプライト＆ GIF）
```bash
python skills/gs-to-sprite/scripts/render_hd2d_sprites.py \
  --anim-json path/to/anim.json \
  --out-dir work/my-char/sprites \
  --size 160 \
  --directions front:0,diag:40,side:90,back:180 \
  --scene-preview
```
- 任意のスプライト解像度に対応（`64`, `80`, `128`, `160`, `224` など）
- 黒・白 2 パス（`#000000` / `#ffffff`）の差分マッティングで 3DGS 特有のエッジのフリンジを大幅に抑制
- 明部を優先した統一パレット減色により、フレーム間の色チラつきを防止

### Flow 3: `gs-to-mesh`（3DGS → 密度場メッシュ → 水密 STL / GLB）
```bash
# 1. Extract watertight surface mesh from 3DGS Gaussian density field
python skills/gs-to-mesh/scripts/extract_density_mesh.py \
  --ply work/my-char/posed.ply \
  --out work/my-char/body_mesh.npz \
  --threshold 0.33 --closing 2 --grid-res 380

# 2. Voxel union + optional miniature base + manifold check + STL/GLB export + 6-view QA
blender -b --python skills/gs-to-mesh/scripts/assemble_watertight_stl.py -- \
  --body-npz work/my-char/body_mesh.npz \
  --out-stl work/my-char/model_25p4mm.stl \
  --add-base --base-diameter-mm 25.4 \
  --render-qa-dir work/my-char/qa_mesh
```

---

## License

MIT License — 詳細は [LICENSE](LICENSE) を参照してください。

> **サードパーティ製モデル・ツールについて**: 任意のワークフローから参照する外部モデルおよびツール（Idol、FLUX.2-dev、DINOv3、TripoSplat、BiRefNet、ComfyUI、Blender、three.js、`@sparkjsdev/spark` など）は本リポジトリには同梱されておらず、それぞれのライセンスに従います。
