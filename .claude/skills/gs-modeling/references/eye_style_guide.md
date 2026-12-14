# 目のスタイル選択・新規パターン作成ガイド（Eye Style Guide）

`gs-modeling` の動く目は [eye_presets.py](../scripts/eye_presets.py) のパラメトリック体系で制御される。
段階 4（顔の調整）に入ったら、**原画の目をドールアイへ無理に当てはめず**、以下の手順で既存プリセットの選択、または新規パターンの作成を行う。

---

## 1. 判定フロー（既存プリセット → カスタム作成 / 新規登録）

1. **登録済みプリセットを確認する**
   ```powershell
   python scripts/eye_presets.py --list
   ```
   - 既存プリセット（`doll`, `anime_sharp`, `realistic` 等）のいずれかに原画の目が近い場合：
     `character_config.json` の `eye_style.preset` にその名前を指定し、必要に応じて微調整パラメータだけを上書きする。

2. **既存プリセットに当てはまるものがない場合（新規作成）**
   - まず全パラメータの仕様を確認する：
     ```powershell
     python scripts/eye_presets.py --schema
     ```
   - 用途に応じて次のどちらかを選ぶ：
     - **A. そのキャラ専用のカスタム目を作る**（一回限りの特殊な目）：
       `character_config.json` に `preset: "custom"` と土台になる `base_preset`（通常は `"anime_sharp"` か `"doll"`）および差分パラメータを書く。
       ```json
       "eye_style": {
         "preset": "custom",
         "base_preset": "anime_sharp",
         "eye_slant": -0.18,
         "upper_arch_outer": 0.56,
         "lash_wing": -0.10,
         "upper_lash_z_ratio": 0.90,
         "default_iris_deg": [38.0, 42.0]
       }
       ```
     - **B. 再利用しやすい汎用パターンを新プリセットとして登録する**（たれ目・ジト目・猫目・三白眼など）：
       [eye_presets.py](../scripts/eye_presets.py) の `EYE_STYLE_PRESETS` に新しいエントリを追加し、`character_config.json` からその名前を指定する。これにより以降の別キャラでも再利用できる。

3. **プレビュー検証**
   - `step4_generate_eyeballs.py` → `step5_merge_ply.py` → `step4b_eyelid_shell_test.py` を通し、正面 `0°`・斜め `±35° / +60°`・半目・閉眼・ウインクをレンダリングして原画と比較する。
   - 目が「フワッと霞む」場合は、`open_eyelid_mask: true`、`iris_edge_sharpness: 1.0`、`sclera_whiteness: 0.85`、`lash_sharpness: 0.95` を確認する。

---

## 2. 代表的な目パターンのパラメータ設計レシピ

既存プリセット（`anime_sharp` または `doll`）を土台に、以下のパラメータを組み合わせることで幅広い目を作成できる：

| 作りたい目パターン | 土台 (`base_preset`) | 主な調整パラメータの目安 |
| :--- | :--- | :--- |
| **たれ目（優しい・タレ目アニメ）** | `anime_sharp` | `eye_slant: -0.16`, `upper_arch_outer: 0.58`, `upper_arch_inner: 0.30`, `lash_wing: -0.08`, `upper_flatness: 0.15`, `upper_lash_z_ratio: 0.90`, `default_iris_deg: [38, 42]` |
| **ジト目（半目・気だるげ・クール）** | `anime_sharp` | `upper_lash_z_ratio: 0.45`, `upper_flatness: 0.65`, `eye_slant: 0.0`, `iris_z_offset_deg: 2.0`, `iris_upper_shadow: 0.48`, `highlights: []`（または極小1点） |
| **つり目美少女（大きめ虹彩＋鋭い目尻）** | `anime_sharp` | `eye_slant: 0.22`, `lash_wing: 0.22`, `default_iris_deg: [40, 44]`, `upper_lash_z_ratio: 0.88`, `glow_strength: 0.55`, `highlights: [[-0.32, 0.26, 4.0, 6.2, 0.95, [1,1,1]], [0.28, -0.26, 2.0, 3.4, 0.85, [1,0.96,0.92]]]` |
| **三白眼（小さめ虹彩・鋭い視線）** | `anime_sharp` | `default_iris_deg: [24, 24]`, `upper_lash_z_ratio: 0.85`, `lower_rim_z_ratio: -1.15`, `pupil_scale: [0.32, 0.34]`, `iris_rim_strength: 0.95` |
| **猫目・獣人・竜目（縦スリット瞳孔）** | `anime_sharp` | `pupil_shape: "ellipse"`, `pupil_scale: [0.14, 0.78]`, `eye_slant: 0.24`, `lash_wing: 0.20`, `glow_strength: 0.35` |
| **菱形／リング瞳孔（ファンタジー・魔眼）** | `anime_sharp` | `pupil_shape: "diamond"` または `"ring"`, `pupil_scale: [0.34, 0.42]`, `iris_edge_sharpness: 1.0` |
| **ハイライトなし（闇落ち・無気力・シリアス）** | `anime_sharp` | `highlights: []`, `glow_strength: 0.0`, `iris_upper_shadow: 0.55`, `upper_shade_strength: 0.38` |

---

## 3. 新規プリセット追加時のチェック項目

`eye_presets.py` に新しいプリセットを登録した場合は、以下を確認する：
1. `python scripts/eye_presets.py --list` に表示されること。
2. `step4_generate_eyeballs.py` と `step4b_eyelid_shell_test.py` でエラーなく生成できること。
3. 開眼 (`0.0`)・半目 (`0.5`)・閉眼 (`1.0`)・ウインクおよび斜め `±35° / +60°` で、白目の飛び出し・肌ベールの被り・二重まぶたが起きないこと。
