# 段階 5: リグ付け ＆ 動画検証（Gate 3・Gate 4・必須）

- 入力: Stage 4 出力 → 出力（確定）: `05_rig/v1/`, `05_rig/check.mp4`
- 順序（逆転禁止）:
  1. 初期パッケージ作成（`step7_build_v1_package.py`）＋ X 線 3 面図・首振り ±18° ＋ `verify_gate.py --gate 3`
  2. GPU スキン用ベース出力（`render_standard_qa_video.py --prepare-only`）
  3. 19 動作診断（`render_basic_motion_set.py`）
  4. **条件該当時は必須**:
     - 装飾品・垂れ物あり → **4d (`rigidify_accessories.py`) → 4c (`refine_skin_weights.py --lock-labels`) → 4e (`rigidify_accessories.py` ケージ骨)**
     - 装飾品なしで `torn_edges_gt1p8_max > 2,000` または `stretch_p99_max > 3.0` → **4c (`refine_skin_weights.py`)**
  5. **確定ウェイト＆ケージで最終動画を両方撮影**:
     ```powershell
     python scripts/render_basic_motion_set.py --config character_config.json --spark-dir <spark_demo> --skin-bin <最終bin> --tag _final
     python scripts/render_standard_qa_video.py --config character_config.json --spark-dir <spark_demo> --skin-bin <最終bin>
     ```
  6. `verify_gate.py --gate 4 --video 05_rig/check.mp4 --num-segments <N> --min-seg-sec 2.0 --out-dir qa` ＋ `.mp4` 本体の独立 QA / 人間確認
  7. `step7_build_v1_package.py --cages <bin>_cages.json`（ケージなし時は `--skin-bin <最終bin>`）で `05_rig/v1/` へ凍結 ＆ `qa/stage_5_handoff.md` 作成

## 装飾品剛体化（4d）＆ ケージ骨（4e）の要点
- `character_config.json` の `rig.accessories` に `type`（`hanging` / `strapped` / `dangling`、[accessory_types.py](../scripts/accessory_types.py)）と `box_min` / `box_max` / `attach_bone` を記述。
- ケージ骨の入った bin からは 4c/4d を再実行できないため、やり直す場合はケージ前の bin（`body_skin_acc_refined.bin` 等）から再開する。
- パッケージ仕様と `rig_cage_bones.json` 契約は [package_v1_spec.md](./package_v1_spec.md)（`gs-modeling` と完全互換）。
