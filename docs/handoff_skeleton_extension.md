# Handoff: 骨格拡張（Skeleton Extension for `gs-modelflows`）

別セッションで `gs-modelflows` のリグ・骨格（`rig_skeleton.json` / `harmonic_dqs.py` / `gs-modeling`）を拡張するための引き継ぎメモです。

## 1. 環境・主要パス
- **スキル本体リポジトリ（Single Source of Truth）**: `D:\gs-modelflows`（remote: `origin/main`）
  - スキル同期コマンド:
    ```powershell
    D:\claude\work\pixal3d-comparison-20261016\venv-comfy\Scripts\python.exe D:\gs-modelflows\install_skills.py --sync-repo --target all --force
    ```
- **作業・テスト用ワークスペース**: `D:\3dgs-doll-poc`
  - テスト用リグ済みキャラ: `D:\3dgs-doll-poc\work\hood-01\05_rig\v1\`（`master_open.ply`, `master_closed.ply`, `rig_skeleton.json`）
  - テスト用ランタンプロップ: `D:\3dgs-doll-poc\work\cage-01\v1_prop\prop.ply`
  - Spark GPU レンダラ: `D:\3dgs-doll-poc\spark_demo`（および `D:\gs-modelflows\renderer\spark_demo`）
- **Python 実行環境**: `D:\claude\work\pixal3d-comparison-20261016\venv-comfy\Scripts\python.exe`
- **環境変数**: `$env:TEMP="D:\3dgs-doll-poc\temp"; $env:TMP="D:\3dgs-doll-poc\temp"; $env:PYTHONIOENCODING="utf-8"`

## 2. 現在の骨格仕様（`schema_version: 2.0` / 21ボーン＋前腕ツイスト2本）
- **座標系**: Blender Z-up, `-Y` forward, `+X` character-left, 身長 `1.0`, 足底 `Z = 0`
- **ボーンローカル軸**: 全ボーン統一（`+X=left, -Y=forward, +Z=up`, `rest_quat_wxyz=[1,0,0,0]`）
- **FK 変換仕様**: `fk[b] = (R, t_head_world, q)` → 任意の点 `p_rest` のポーズ後座標は `R @ (p_rest - head_rest) + t_head_world`
- **現行 21 ボーン一覧**:
  - 体幹・顔: `root`, `spine_lower`, `chest`, `neck`, `head`, `eye_L`, `eye_R`
  - 右腕: `clavicle_R`, `upper_arm_R`, `forearm_R`, `hand_R`（実行時に `forearm_twist_R` を自動追加）
  - 左腕: `clavicle_L`, `upper_arm_L`, `forearm_L`, `hand_L`（実行時に `forearm_twist_L` を自動追加）
  - 脚: `thigh_L`, `shin_L`, `foot_L`, `thigh_R`, `shin_R`, `foot_R`

## 3. 関連ソースファイル
- スキニング・FK コア: `D:\gs-modelflows\shared\harmonic_dqs.py`
- 骨格フィッティング: `D:\gs-modelflows\skills\gs-modeling\scripts\step2_fit_skeleton.py`
- v1 パッケージ凍結: `D:\gs-modelflows\skills\gs-modeling\scripts\step7_build_v1_package.py`
- GPU スキニング QA 動画: `D:\gs-modelflows\skills\gs-modeling\scripts\render_standard_qa_video.py`
- Spark GPU スキニング描画: `D:\gs-modelflows\renderer\spark_demo\capture.js`
- 下流スキル（互換維持が必要）: `skills\gs-to-sprite\`, `skills\gs-to-mesh\`, `skills\gs-stage\`

## 4. 骨格拡張の方向性（新セッションで最初に優先度をヒアリング）
1. **揺れもの（Secondary Motion）ボーン**: マント裾（`cape_back / cape_L / cape_R`）、スカート、リボン、長髪テールなどの自動配置＆慣性揺れ
2. **人型関節の細分化**: `pelvis` / `spine_mid`（背骨3分割）、つま先（`toe_L / toe_R`）、指／握り（`grip_R / grip_L`：ランタン等のプロップ把持精度向上）
3. **外部モーション互換（Kimodo / BVH / SMPL / Mixamo リターゲット）**: 外部スケルトンとのボーン対応表＋`anim.json` 変換アダプタ
4. **非人型・デフォルメ骨格対応**: 四足・マスコット・妖精など人型以外のアーキタイプ対応

## 5. 必須制約・検証ルール
- 既存の `v1/` パッケージ（`hood-01`）および `gs-to-sprite` / `gs-to-mesh` / `gs-stage` との**後方互換を壊さないこと**（新ボーンはオプション／デフォルト補完）
- 変更後は `hood-01` で実際にリグ再構築またはポーズ・QA 動画検証を行い、ケープ破綻や関節ちぎれがないことを目視確認する
- 完了後 `install_skills.py --sync-repo --target all --force` で全エージェントへ同期し、`gh auth git-credential` 経由で `origin/main` へ push する
