# 段階 5: リグ付け（Gate 3・Gate 4・必須）

- 入力: 段階 4 の出力 → 出力（確定）: `05_rig/v1/`（パッケージ）, `05_rig/check.mp4`
- **すべてのキャラで必ず行う。** ボーン・ウェイト・`v1/` パッケージ・首振り ±18° の確認・短い確認動画までを 1 段階とする。
- 順序: 数値の検査（`verify_gate.py --gate 3`・`--gate 4`）→ 自分の確認（X 線 3 面図、動画本体）→ 独立 QA → 完了時に動画で報告。
- 調整中に撮るのはポーズ 1〜2 枚。

## 1. ボーンとウェイト・`v1/` パッケージ

- [step7_build_v1_package.py](../scripts/step7_build_v1_package.py) と [harmonic_dqs.py](../scripts/harmonic_dqs.py)（3D kNN 調和ラプラシアン＋DQS＋前腕ツイスト＋動的スプラット補間）で骨格・ウェイト・`v1/` パッケージを作る。パッケージの構成は [package_v1_spec.md](./package_v1_spec.md)。
- 骨格は点群の実測（断面重心・ランドマーク）から求め、キャラ固有の固定値を書かない。
- **頭蓋骨の剛体化**: `compute_harmonic_skin_weights` で顎より上（顔・目・口・髪・帽子・顔のアクセサリー）を `head = 1.0` の剛体にする。頭から 3D でつながる背面・側面の長い髪も `head` に含める（[character_conditions.md](./character_conditions.md)）。
- 腕の大振り・上体の回転の符号とジンバルの注意は [package_v1_spec.md](./package_v1_spec.md) のトラブルシューティング。

## 2. 首振り ±18° の確認（必須）

- 段階 4 の目・まぶた・口を `head` に追従させた状態で、首を左右 ±18° 振った顔の拡大を撮る。目の輪郭線・眼球・口が顔面からずれない・浮かないことを確かめる。
- ずれる場合は、口の `w_mouth_anchor`、まぶたシェルの追従先、`head` に入っていない顔の部分を先に疑う。

## 3. 確定時のリグ検査（Gate 3）

- `verify_gate.py --gate 3`（全ボーンの内包 `<= 0.004`・断面重心のずれ・左右対称・X 線 3 面図）。3 面図は [render_rig_preview_blender.py](../scripts/render_rig_preview_blender.py)。
- 自分で X 線 3 面図とポーズ 1〜2 枚を見て、関節位置が自然か、ポーズで破綻しないかを確かめる。

## 4. GPU ベース出力 → 基本動作診断 → リウェイト＆ケージ → 最終確認動画（Gate 4）

> [!IMPORTANT]
> **実行順序を絶対に逆転させないこと**:
> 未調整の初期ウェイトのまま `check.mp4` を確定してはならない。必ず **「ベース出力（`--prepare-only`）→ 4b 診断 →（条件該当時は必須）4d 剛体化 → 4c リウェイト → 4e ケージ → 確定 `--skin-bin` / `--cages` で `basic_motion_set` と `check.mp4` を両方撮影 → Gate 4 人間確認 → `v1/` 凍結」** の順で進める。

### 4a. GPU スキン用ベース出力（動画撮影は後回し）
- [render_standard_qa_video.py](../scripts/render_standard_qa_video.py) を `--prepare-only` で実行し、`frames/qa_suite_<asset>_anim/` に `body_base.ply`・初期 `body_skin.bin`・`rest_eyes_mouth.ply`・ベース `anim.json` だけを書き出す：
  ```powershell
  python scripts/render_standard_qa_video.py --config <character_config.json> --spark-dir <spark_demo> --prepare-only
  ```

### 4b. 基本動作確認セットによる診断（`mode: humanoid`、必須）
- [render_basic_motion_set.py](../scripts/render_basic_motion_set.py) で関節ごとの 19 動作を回し、破綻と数値（`qa/basic_motion_metrics.json`）および最適化用ポーズ（`qa/basic_motion_poses.npz`）を取得する：
  ```powershell
  python scripts/render_basic_motion_set.py --config <character_config.json> --spark-dir <spark_demo>
  ```
- 19 動作・各 `>= 2.0` 秒（12 fps）: 頭（うなずき・首振り ±45・首かしげ）／胴（おじぎ・反り・ひねり ±40・横曲げ）／腕（両腕の外転で真上まで・前から真上・抱え込みと背中側・ひじ 140°・前腕ひねり ±80・手首）／脚（深いしゃがみ・もも上げ左右・脚の横上げ左右・前蹴りと後ろ振り）／全身（その場 360° 回転で背面・横歩き・床の物を拾う）。腕・脚は左右両方。
- 脚の付け根の補正: `thigh_L/R` の親が `spine_lower`（股関節の高さが支点）のリグでは、腰を曲げると脚ごと傾く。スクリプトは `thigh` の回転を骨盤基準で書き、`thigh_loc = R_spine_lower^T @ R_thigh` で腰の回転を打ち消す（上体だけが曲がる）。ほかのモーションを書くときも同じ補正を入れる。
- **4c / 4d / 4e の発動基準（条件に該当したら必須・スキップ禁止）**:
  1. **装飾品・垂れ物（カバン・ポーチ・ランタン・下げ飾り・長いリボン・触手・背負い物など）があるキャラ**: **4d（剛体化）→ 4c（`--lock-labels` リウェイト）→ 4e（ケージ骨）を必須実行**。
  2. **装飾品がないキャラでも、4b のいずれかの動作で `torn_edges_gt1p8_max > 2,000` または `stretch_p99_max > 3.0` がある場合**: **4c（リウェイト）を必須実行**。
  3. **広袖（振り袖）・長い羽織・ロングスカート等の連続布で、4c 後も `stretch_p99_max > 5.0` や腕上げ時の粉々裂けが残る場合**: 4c の微小勾配更新だけでは胴・腕・脚の初期ウェイト境界の裂けは直らない。そのまま「完了」とせず、原因（初期ウェイトの境界・袖の分離要否）を特定して追加対策またはユーザーへ方針確認する。

### 4c. 基本動作セットでウェイトを再調整する（条件該当時必須）

- [refine_skin_weights.py](../scripts/refine_skin_weights.py) が `qa/basic_motion_poses.npz` の姿勢を使い、近傍辺の伸びが大きいフレーム（最大 36 枚・1 動作 4 枚まで）でウェイトを最適化する。
  `python refine_skin_weights.py --config <character_config.json> --spark-dir <spark_demo>`
- 動かす点: いずれかのフレームで辺の比が `> 1.4` か `< 0.6` の点と、その kNN 2 リング。頭蓋骨（`head >= 0.995`）は固定。候補ボーンは近傍のウェイト上位 6 本。
- 目的関数: 辺の長さの log 比の二乗（±1 でクリップ、LBS 近似）＋ウェイトのなめらかさ（`--lam-smooth`）＋元のウェイトからの差（`--lam-fid`）。射影勾配法＋バックトラッキングで、合計値が必ず下がる。
- 採否: GPU と同じ上位 4 本・8 bit に詰めたあと、実際の DQS で `bad 辺が減り、かつ裂け（> 1.8）が増えない` ときだけ `frames/qa_suite_<asset>_anim/body_skin_refined.bin` と `skin_weights_refined.npz` を書く。報告は `qa/skin_refine_report.json`。
- 確認: `render_basic_motion_set.py --skin-bin body_skin_refined.bin --tag _refined` で同じ基本セットを撮り直し、`qa/basic_motion_metrics_refined.json` と前の数値を並べる。
- `v1/` へは、step7 を `--skin-bin <採った bin>` 付きで回すと `skin_weights.npz` に入る（ケージまで進めたときは 4e の `--cages` で入る。[package_v1_spec.md](./package_v1_spec.md) の 1b）。付けなければ v1 は調和ウェイトのまま。
- 装飾品があるキャラは、先に 4d で装飾品を剛体にしてから、そのウェイトを出発点に `--lock-labels` を付けて再調整する。ケージ式（4e）は、再調整の後に最後に掛ける。

### 4d. 装飾品の剛体ウェイト（カバン・ランタン・タンク・下げ飾り・長いリボン等、該当キャラは必須）

- 体に付いた硬い小物は、調和ウェイトのままだと下の骨の混ぜ合わせ（例: `spine_lower 0.6 + thigh_R 0.2 + shin_R 0.14`）になり、脚と一緒に曲がって裂ける。4c の再調整だけでは装飾品の数値が悪化することがある。
- [rigidify_accessories.py](../scripts/rigidify_accessories.py) が装飾品の全点に **同じウェイト**（DQS で 1 つの剛体変換）を与え、体と接する薄い帯（`blend_width`、既定 0.015）だけ体のウェイトへなめらかにつなぐ。
- つなぐ先は、ウェイトが剛体ウェイトに近い体の点（L1 距離 `< blend_compat`、既定 0.4。ベルト・肩ひもの接点）だけ。脚・腕のそばは剛体のままにして、そこは継ぎ目（すき間）として扱う。最寄りの体の点へ無条件につなぐと、ももの横に下がるカバンにもものウェイトが入り、内側の伸び p99 が 10 を超えた（0.8 でもランタンで 4.0、0.4 で 1.3 以下）。
- 設定は `character_config.json` の `rig.accessories`。Spark 座標（`x+` = キャラの左、`y-` = 前、`z` 上）の箱と、箱の中で除く体・服の色（HSV）を書く。
  ```json
  "rig": {"accessories": [
    {"name": "bag_R", "box_min": [-0.32, -0.24, 0.17], "box_max": [-0.03, 0.02, 0.56],
     "body_colors": [{"hue": [0.5, 0.85], "v_max": 0.40}], "attach_bone": "spine_lower"},
    {"name": "tanks_back", "box_min": [-0.12, 0.092, 0.36], "box_max": [0.13, 0.20, 0.665],
     "body_colors": [{"hue": [0.5, 0.85], "v_max": 0.40}]}
  ]}
  ```
  - 切り出し: 箱の中 → 体の色を除く（kNN 多数決でならす）→ kNN の連結成分（`link` 0.012）で `min_comp`（最大成分の 0.05 倍）未満を捨てる。
  - ウェイト: `attach_bone` があればその骨 1 本、なければ接触点（`contact_r` 0.02 以内の体の点）の平均を上位 4 本に丸めたもの。ベルトに吊るす物は `spine_lower`、背負う物は接触点の平均が目安。
  - 箱と色は、正面・背面・側面の投影と水平断面で、体の面（脚の筒・胴の背面）がどこにあるかを測ってから決める。体の色と装飾品の色が近いときは箱を狭める。
- 実行と確認:
  `python rigidify_accessories.py --config <character_config.json> --spark-dir <spark_demo>`
  → `frames/qa_suite_<asset>_anim/body_skin_accessory.bin`・`accessory_labels.npy`、`qa/accessory_seg.png`（4 方向の投影でラベルを色分け）・`qa/accessory_report.json`（点数・ウェイト・前の平均ウェイト）。ラベルが箱からはみ出していないか、体の面を拾っていないかを `accessory_seg.png` で確かめる。
- 続けて 4c を装飾品固定で回す:
  `python refine_skin_weights.py --config <cfg> --spark-dir <spark_demo> --skin-bin body_skin_accessory.bin --lock-labels accessory_labels.npy --out-bin body_skin_acc_refined.bin`
  （ラベル `> 0` の点は動かさない。採否に「各装飾品に触れる辺の裂けが増えない」が加わる。報告は `qa/skin_refine_report_body_skin_acc_refined.json`）
- `render_basic_motion_set.py --skin-bin body_skin_acc_refined.bin --tag _acc` で撮り直す。`accessory_labels.npy` があると `qa/basic_motion_metrics_acc.json` の各動作に `accessory` の数値（装飾品の内側の辺の伸び p99・bad 辺数、体との継ぎ目の裂け・つぶれ）が入る。内側は剛体なので約 1.0 になる。継ぎ目の裂けは、脚が装飾品から離れる動き（もも上げ・脚の横上げ）で増えることがある。

### 4e. ケージ骨で装飾品を脚・腕から押し出す（4d の後、揺れ・垂れ物があるキャラは必須）

- 4d の剛体の装飾品は、脚・腕が振られると中へめり込む。ケージ式は装飾品ごとに **専用の骨**（`cage_<name>`、体の骨の後ろに追加）を足し、毎フレーム、吊り点（pivot）まわりの回転で手足のカプセルから押し出す。装飾品は 1 つの剛体のまま曲がらず、揺れて逃げるだけ。慣性はなく準静的。
- 処理は [accessory_cage.py](../scripts/accessory_cage.py)。基本の変換は 4d と同じ（base ウェイトの DQS）。その上で、カプセルへの食い込み（静止時からの増分）＋ばね＋前フレームとの差（減衰）を最小にする回転を L-BFGS-B で求める。上限は `max_deg`。カプセルは手足の骨（thigh・shin・foot・upper_arm・forearm・hand）で、半径は静止の点の距離 p60。
- 設定: `rig.accessories` の各要素に、装飾品の性質に合う **種別** `"type"` を 1 つ書く。数値は種別の既定が入り、要素に直接書いた値が優先される。種別がなければ従来どおり（`"cage": true` を直接書いてもよい）。
  - `hanging`: ベルト・フックから下がる物（カバン・ポーチ・ランタン）。ケージあり、pivot は上 15%（z）の重心、手足のカプセルから逃げる。`attach_bone` は `spine_lower` が目安。
  - `strapped`: 胴に固定して背負う物（タンク・リュック）。ケージなし（胴と一緒に動く剛体）、`blend_width` 0.015。
  - `dangling`: 頭や背中から長く垂れる物（触手・長い布・しっぽ）。ケージあり、pivot は上 15%（付け根）の重心、手足のカプセルから逃げる。`attach_bone` は `head` など付け根の骨。生成時に頭へ 1.0 で付いている場合は `from_bones: ["head","neck"]`（と `from_min` 0.5）で、その骨のウェイトが大きい点だけを切り出す。
  - 種別の中身と足し方は [accessory_types.py](../scripts/accessory_types.py)。新しい性質の装飾品が出たら `ACCESSORY_TYPES` に 1 項目足す。新しい動き（例: 2 本の骨でぶら下がる物）が要るときだけ、読む側（`rigidify_accessories.py`・`accessory_cage.py`）にキーを足す。
  - 種別が持てるキー: `cage`、`pivot_mode`（`top` / `contact`）、`collide`（押し出す相手の骨名の接頭辞）、`blend_width`、`max_deg`（既定 60）、`spring_rad`（0.35）、`pen_scale`（0.01）、`damping`（0.5）、`attach_bone`。`pivot`・`from_bones`・`from_min` は要素に直接書ける。
  - 知らない種別名を書くと、知っている種別の一覧を出して止まる。`qa/accessory_report.json` の各装飾品に、使った `type` と実際の設定（`settings`）が入る。
  ```json
  {"name": "bag_R", "type": "hanging", "attach_bone": "spine_lower", "box_min": [...], "box_max": [...], "body_colors": [...]},
  {"name": "tanks_back", "type": "strapped", "box_min": [...], "box_max": [...], "body_colors": [...]}
  ```
- ケージでは `blend_width` の既定が **0**（体への帯なし）。帯を付けると、回転したときに帯が引き裂かれる。実測では、カバン内側の伸び p99 が帯ありで 11.7、帯なしで 1.0。継ぎ目は、すき間として扱う。
- 順序（守らないとスクリプトが止まる）:
  1. 4d の `rigidify_accessories.py`（ケージなし）
  2. `refine_skin_weights.py --lock-labels`
  3. ケージ付きで `rigidify_accessories.py` を **最後に 1 回**
  4. 撮影
  5. `step7_build_v1_package.py --cages <bin>_cages.json` で `v1/` に書き出す（step7 の後に骨や master を直してあれば `--skeleton` と `--master` で今のものを渡す）

  ケージ骨の入った bin・姿勢（`<bin>_cages.json` がある、または `cage_` 骨がある）から `refine_skin_weights.py` や `rigidify_accessories.py` をやり直そうとすると、エラーで止まる。ケージ前の bin（例: `body_skin_acc_refined.bin`）から始め直す。
  ```
  python rigidify_accessories.py --config <cfg> --spark-dir <spark_demo> --skin-bin body_skin_acc_refined.bin --out-bin body_skin_cage.bin
  python render_basic_motion_set.py --config <cfg> --spark-dir <spark_demo> --skin-bin body_skin_cage.bin --tag _cage
  ```
- 出力: `body_skin_cage.bin` と `body_skin_cage_cages.json`（ケージ骨の名前・pivot・base ウェイト・サンプル点）。
  - `render_basic_motion_set.py` は、bin と同じ名前の `_cages.json` を自動で読む（別の場所なら `--cages`）。
  - json がないのにケージ骨を使う bin を渡すと、`bone index >= n` のエラーで止まる。
  - manifest の `numBones`・`basic_motion_poses_<tag>.npz` の `skin_bones` は、ケージ骨を含む。
- 数値: `qa/basic_motion_metrics_cage.json` の各動作の `cage` に、装飾品ごとの値が入る。
  - `deg_max`: 最大の回転角
  - `pen_pts_before/after_max`: 押し出す前と後の、食い込み点数の最大
  - `pen_depth_before/after_max`: 同じく、食い込みの深さの最大
- `render_standard_qa_video.py` も `--skin-bin` と `--cages`（`<bin>_cages.json` 自動解決）に対応しており、4c/4d/4e の確定ウェイト＆ケージ骨の押し出しを反映した標準 QA 動画（`05_rig/check.mp4`）を直接撮影できる。
- **4f. 確定ウェイト＆ケージでの最終検証動画撮影（必須・Gate 4）**:
  4c/4d/4e で確定した `<最終bin>`（例: `body_skin_cage.bin`、ケージ不要時は `body_skin_refined.bin` または `body_skin.bin`）を使って、**必ず標準 QA 動画（`check.mp4`）と基本動作セットの両方を同じ確定ウェイト＆ケージで撮影**する：
  ```powershell
  python scripts/render_basic_motion_set.py --config <cfg> --spark-dir <spark_demo> --skin-bin <最終bin> --tag _final
  python scripts/render_standard_qa_video.py --config <cfg> --spark-dir <spark_demo> --skin-bin <最終bin>
  ```
  - `render_standard_qa_video.py` は `05_rig/check.mp4` を自動更新し、使用した `head_ply` / `skin_bin` / `cages_json` / `eye_preset` を `qa/standard_qa_suite_meta.json` に記録する。
  - `verify_gate.py --gate 4 --video 05_rig/check.mp4 --num-segments <N> --min-seg-sec 2.0 --out-dir qa` を実行し、独立 QA・人間確認は **必ず確定ウェイト＆ケージが反映された `.mp4` 本体** で行う。
- **4g. `v1/` パッケージ凍結**:
  最後に `step7_build_v1_package.py --cages <bin>_cages.json`（ケージなし時は `--skin-bin <最終bin>`）で `v1/` に書き出し、`05_rig/v1/` へ同期する（`rig_cage_bones.json`・`skin_weights_cage.npz`・`skin_weights.npz`。詳細は [package_v1_spec.md](./package_v1_spec.md) の 1b）。毎フレームの押し出しは実行側が行う。
- 実測（深海郵便配達員、判定ではなく数値だけ）: 凸包への食い込み点数（剛体 → ケージ）。
  - カバン: 54613 → 42508
  - ランタン: 29004 → 23442
  - タンク: 10138 → 10379（ほぼ同じ）
  - 腕の動作（A2〜A4）は変わらない。体と装飾品の継ぎ目の裂けは、1 動作あたり最大 約 1900。
  - 種別（カバン・ランタン `hanging`、タンク `strapped`）: カバン 38406、ランタン 23279、タンク 10105。体の伸び p99 は全部ケージとほぼ同じ。タンク内側の伸び p99 は 1.14〜1.28（帯 0.015 による、と推定）。
- 実測（4625、触手 3 本を `dangling`、判定ではなく数値だけ）: torn 点数（触手の種別なし → `dangling`）は H1 1083 → 1298、T1 1881 → 2124、W3 2760 → 2653、L1 1486、腕だけの動作（A1〜A6）は 83〜1079。

## 5. 完了

- Gate 3・Gate 4・独立 QA が通ったら `v1/` を凍結し、`qa/stage_5_handoff.md` を書き、ユーザーへ動画で報告する。
- 演技ムービー・納品用の動画、下流スキルへの受け渡しは [options.md](./options.md)。
