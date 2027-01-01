# 工程の境界

scripts/make.py が各工程を接続する。工程間で相手の実装を import しない。受け渡しの型と検証は scripts/contracts/stages.py、保存形式と既存の表の検査は contracts/schema.py に置く。

| 工程 | 入力 | 責務と出力 |
|---|---|---|
| measure/ | 原画と測定モデル | 番号付き領域、かけら、線幅、色変化、関節候補を measured/ に保存する。部品名は付けない。 |
| infer/ | Measured と parts.json、relations.json | 対応、重なり、取付先、測定値の採否を確定する。visibility.py が配置順、端の遮蔽、開口、経路、条件付き輪郭、縁の有効区間を Inferred として construction.npz に保存する。 |
| place/ | PlacementInput | 骨格と素体を作り、頭蓋との交差、接触、包含、部品の厚みを求める。placement.json、values.npz、ink.npz に立体と色の対応を保存する。点の間隔は sampling.json に分ける。 |
| build/ | Placed | 配置済みの形状をサンプリングし、法線と色を求め、units/ と組立結果を出力する。形状、帰属、配置は変更しない。 |
| review/ | 組立結果、配置結果と比較資料 | 原画と比較する。make.py が比較用の views.npz と owners.png を引き継ぐ。配置と生成は両ファイルを参照しない。 |

立体に依存する条件は、推論時に規則を決めて配置時に評価する。例えば遠側の輪郭には実測端、採用可能な端、頭蓋との交差を調べる列を保存する。place/sections.py は実際の頭蓋の投影でその条件を評価する。部品番号から遮蔽を判定し直さない。

## 拡張と検証

- 測定方式は make.py の MEASURE、回答の処理方式は INFER、生成方式は BUILD に登録する。現行の選択肢は順に --backend local、--backend agent、--format gaussian。省略時も同じ。
- common/ は複数工程で使う配列、座標、表の処理、geometry/ は配置・生成・評価で共用する面の計算を持つ。工程の呼び出しや工程固有の判断を共通側に移さない。
- 旧版の inferred/ と placed/ は互換性がない。既存の measured/ と回答を保持し、別の作業フォルダーで infer、place、build の順に作成する。CLI は直前の工程の記録を検査し、前工程を自動実行しない。
- scripts/ からリポジトリ直下と gs-character-modeling/scripts を PYTHONPATH に入れ、次を実行する。

    python -B -m unittest checks.Describe checks.Ends checks.Around checks.Stages checks_shape tests.test_architecture

追加した工程間の読込、データ項目、依存方向は tests/test_architecture.py でも検証する。工程分離の検査と形状の比較は別に行う。
