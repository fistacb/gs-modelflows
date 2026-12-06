# 段階 1: 入力の前処理 ＆ 比例・肌色自動算出（Gate 0）

- 入力: 原画 → 出力（確定）: `01_input/front_rgba.png`, `01_input/landmarks.json`, `character_config.json`
- 順序: 背景透過（エッジ除染）→ `gate0_check_input.py` → `measure_landmarks.py` → `derive_config_from_landmarks.py --write`

## 原画の条件
- **単一正面図を優先**: 4 面シートより高解像度な単体正面図 1 枚が安定する（4 面シートしかない場合は `step0_prep_image.py` で正面切り出し）。
- **ポーズ**: 75°〜85° のリラックス A/T ポーズ、手のひら正面、閉じた口〜穏やかな微笑み。
- **解像度**: 顔幅 `>= 120 px` 目安。足りない場合は高解像度へ差し替えるか [part_swap.md](./part_swap.md) を計画に組み込む。

## 手順
1. **背景透過 ＆ エッジ除染**:
   - 基本は [step0_prep_image.py](../scripts/step0_prep_image.py) を実行（既定で `01_input/front_rgba.png` へ出力し、半透明境界の背景色滲みを最近傍の前景ピクセル色で自動除染する）。
   - 背景と服が同色・グラデーション・細い髪が多い場合は [step0_matte_comfy.py](../scripts/step0_matte_comfy.py)（ComfyUI BiRefNet）を使う。
   - 透過プレビュー（`front_rgba_preview.png`）を 1 枚確認し、髪・腕の間の白残りや明色パーツの穴あきがないことを確認する。
2. **Gate 0 数値検査**:
   ```powershell
   python scripts/gate0_check_input.py --config character_config.json --raw-crop 01_input/front_raw.png --rgba 01_input/front_rgba.png
   ```
3. **ランドマーク計測**:
   - `measure_landmarks.py` で `eye_l`, `eye_r`, `mouth`, `chin`, `neck_base`, `shoulder`, `waist`, `robe_hem`, `ankle` 等を計測し `01_input/landmarks.json` に保存する。
4. **比率・スタイルプリセット・肌色モデルの自動算出（v2 必須）**:
   ```powershell
   python scripts/derive_config_from_landmarks.py --config character_config.json --write
   ```
   - `landmarks.json` と原画（`image_size` 一致のソース画像を自動解決）から目のスタイルプリセット（`doll` / `anime_sharp` / `realistic`）を自動判定し、`eye_z_range`, `face_z_range`, `neck_z_range`, `eyeball_radius`, `socket_exclusion_radius`, `eyelid_shell_rx_rz`, `shoulder_half_width` 等と、頬領域の CIE Lab 肌色モデル（`derived_skin_2d`）を `character_config.json` へ書き込む。

## 確定の条件
- `gate0_check_input.py` PASS、透過漏れ・白フリンジなし、`01_input/landmarks.json` あり、`derive_config_from_landmarks.py --write` 完了。
