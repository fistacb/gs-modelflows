---
name: gs-rig-v3
description: gs-modeling-v3 で整えた静的3DGS PLYを入力に、正面計測ボーン・4接合タイプ多層ケージ（draped/slung/rooted/cinched）・部位バリアDQS・3層サーフェス可動アイ＆肌色薄い瞼で、既存互換の v1/ リグパッケージを構築する。Use for rigging v3 static 3DGS characters with layered cages and surface-sliding eyes.
---

# GS Rig v3

## 役割と前提

- 入力は `gs-modeling-v3` の確定出力ディレクトリ（`final.ply`, `qa.json`, `front.png`, 必要なら `ids/*.npy`）。未整列・未クリーンな生PLYをそのままリグ付けしない。
- 自動色推定や固定頭身テンプレートに頼らず、登録済み正面座標（`qa.json`）上の計測と明示パーツIDで骨格・ケージ・可動アイを構築する。
- 出力は既存の `v1/` 契約（Z-up / -Y正面 / height=1.0 / `master.ply`, `rig_skeleton.json`, `skin_weights.npz`, `cages.json`, `meta.json`, `eyes/`）と互換。既存の `gs-to-sprite` / `gs-pose-from-ref` / `gs-stage` へそのまま渡せる。
- 環境は Python 3.10+ で `python -m pip install -r requirements.txt`（`gs-modeling-v3` と同一 venv で動作）。出力先は未作成ディレクトリを指定（上書き不可）。

## 手順

1. **パーツIDを切り出す**（既に v3 の `attach` で分離済みの `.npy` があればそのまま流用可）：
   `scripts/select_parts.py` で 2Dポリゴン・矩形・奥行き・色・3D連結成分・除外IDを組み合わせて `.npy` 保存する（`--out` 指定時は軽量サマリJSONのみ出力）。

```sh
python scripts/select_parts.py work/project/pass03/attach.npz --box 64 224 -20 156 310 120 --exclude work/project/ids/tube.npy --out work/project/ids/apron.npy
```

2. **リグ計画（`rig_plan.json`）を書く**：
   [リグ計画形式](references/rig_plan.md) を読み、`joints`（正面2D計測点）、`parts`（各パーツの `.npy` と接合タイプ `draped` / `slung` / `rooted` / `cinched`）、任意で `eyes`（3層サーフェス可動アイ）を記述する。

3. **3段チェックでリグ生成＋`v1/` 出力を実行する**（無駄なレンダリングとトークン消費を抑える）：
   - **Step A（レンダリングなし・0.5秒）**：`--diagnose-only --auto-repair` で引き裂け率・剛体歪み・左右脚混線を数値チェック＆自動補正（手袋の取り残し・背面裾の縦割れを自動リペア）する。
   - **Step B（軽量静止画QA）**：数値チェック通過後、`rig_qa.png`（`0° / 45° / 90° / 180°` 背面含む）・`eyes_qa.png` を1回だけ出力して目視確認する。
   - **Step C（人間向け360°ムービー）**：Step A〜B を通った確定版だけで `--auto-repair --movie-frames 72` を付けて 360° テストムービー（`rig_test.mp4`）を1回だけ生成する。

```sh
python scripts/run_rig.py work/project/pass03 work/project/rig_diag --plan rig_plan.json --diagnose-only --auto-repair
python scripts/run_rig.py work/project/pass03 work/project/rig01 --plan rig_plan.json --auto-repair --movie-frames 72
```

## 採否と目視確認

- `rig_qa.png`（`neutral`, `walk_step`, `arms_up`, `bow_wink` × `0° / 45° / 90°`）と `eyes_qa.png`（左右・斜めの視線、ウインク、両目閉じ）を目視確認する。
- 視線は両目に共通の移動量を使い、白目の開口・虹彩のサイズと位置に応じて自動で抑える。
  `eyes_qa.json` に要求値と適用値、虹彩の残存量を出す。正面の目の位置ずれ・白目や瞼の見た目は別途確認する。
- 確認項目：①剛体パーツ（`slung`）が1ミリも歪んでいないか、②腕上げ・歩行で脇腹・股・手袋境界にちぎれがないか、③衣服（`draped`）が脚を逃がしているか、④閉じ瞼が素の肌色に馴染み前髪の奥に収まっているか。
- 境界ちぎれが出たらウェイトをごまかさず、`select_parts.py` でパーツID境界（ポリゴン・色・除外）を直して再実行する。
- 開発用チェック：`python -B scripts/test_cli.py`（合成データで全機能テスト、数秒で完了）。

## 動画・演技向け拡張機能

- **ハンドソケット把持（`sockets`）**：`hand_R` / `hand_L`（親ボーン・掌位置・把持半径・前腕ベクトル）を自動検出し `v1/rig_skeleton.json` に出力。`attach_prop_to_socket()` は `twist_free=True`（ハンマー等の縦振り面保持）と `upright_blend`（剣・マグカップ等の上向き安定保持）に対応。
- **自動頭部クリアランス（`apply_head_clearance()`）**：頭部＋帽子の実効半径 `head_bounds` を自動計測し、掲げた武器が帽子・顔に干渉しそうなときに肩外転と手首外向きチルトで自動回避する。
- **笑顔ウィンク瞼（`blink_style="smile"`）**：通常の下げ瞼（`"neutral"`）に加え、上瞼＋頬の持ち上がりが目の中央で合わさる上に凸の `^` アーチを生成。閉眼時は裏の虹彩をフェードアウトして輪郭ノイズを防止。
- **Kimodo BVH リターゲット（`scripts/retarget_kimodo_v3.py`）**：Blender 不要で Kimodo SOMA 30fps BVH を 12ボーンへ変換（T→Aポーズ腕補正・`leg_scale`・帽子のつば回避 `min_head_pitch_deg` 付き）。
