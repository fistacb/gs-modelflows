# 段階 2: 生成 ＆ v2 正規化（2〜4 シード比較）

- 入力: `01_input/front_rgba.png` → 出力（確定）: `02_gen/chosen.ply`, `02_gen/choice.md`
- 途中: `02_gen/seeds/seed_<n>.ply`, `02_gen/seeds/seed_<n>.meta.json`, `02_gen/seeds_sheet.png`

## 生成器（Idol 既定 / TripoSplat 切替可）
- 既定は `speridlabs/idol`（正面デザイン一致・直立安定性ともに上）。`--generator triposplat` で切替可。
- `step0_generate_ply.py` は既定で `01_input/front_rgba.png` を読み込む。

```powershell
python scripts/step0_generate_ply.py --config character_config.json --seeds 46,102
python scripts/step1_normalize.py outputs/step0_raw_262144_idol_s46.ply 02_gen/seeds/seed_46.ply
```

## v2 正規化（`step1_normalize.py`）の自動化内容
- **座標統一**: Z-up・-Y 正面・高さ `1.0`・足元 `Z = 0`・SH0・logit opacity・log scale。
- **Idol 安全ピッチ補正**: Idol は重力方向が既に揃っているため、ロングスカートやヒールで靴底フィットが暴れないよう `±8°` クランプ＆異常傾斜ガードを適用。
- **初期クリーン自動適用**:
  - 低不透明度・kNN 統計外れ値の除去
  - 過大スプラット除去＆クランプ（絶対上限 `--max-splat-scale 0.018` に加え、局所 6-NN 間隔比 `> 5.2×` の半透明ハローを除去・不透明な境界帯スプラットを `4.5×` 間隔へ均一クランプし、細部にピンホールを開けずに `oversize_count` をゼロ近傍へ抑える）
  - 孤立小塊（背景ポケット由来の浮遊塊等）の自動除去（kNN 連結成分で最大成分の `2%` 未満を除去、`--min-comp-ratio 0.02`）
- **健康指標の自動出力**: `.meta.json` の `health` に `trunk_lean_deg`, `sole_tilt_deg`, `oversize_count` を直接出力する。

## シード選定手順
1. 2〜4 シードを生成・正規化し、`.meta.json` の `health` と点数・NaN を確認する（数値で落ちたシードはレンダーしない）。
2. `render_views.py`（全身 `0° / 90° / 180°`、顔 `0° / +60°`）＋ `make_sheet.py` で `02_gen/seeds_sheet.png` を作成。
3. **細部ではなく、姿勢・正面比率・頭部の厚み・背面の破綻の少なさ**で 1 つ選び、`02_gen/chosen.ply` と `02_gen/choice.md` を確定する。
