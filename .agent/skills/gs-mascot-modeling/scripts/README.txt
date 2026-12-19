preview.html をブラウザで開くと、ドラッグで回転し、各スライダーで表情と骨格を動かせます。ビューアはモデルを内蔵します。
static.ply は表示用です。rig.ply は閉眼・閉口線の非表示点も含みます。頂点の順序を変更しないでください。
Python 3.10+ と NumPy で python runtime.py pose.ply --preset neutral を実行できます。
--set 名前=値 名前=値 で変更します。出力先は新規ファイルを指定してください。制御名と範囲は skeleton.json の controls、ポーズは presets にあります。
座標は右手系、Z上、−Y正面、Rは画面左。weights.bin は各点に little-endian uint16 のパーツ番号、骨番号（ともに0始まり、単一骨に重み1）。key_*.bin は little-endian uint32 点番号と float32 の位置差分3値。動作順は runtime.py を参照してください。
Blenderでは空のシーンのオブジェクトモードでテキストエディタから blender_import.py を開いて実行。Mascot.Rig をポーズモードで回転、Mascot.Splats のシェイプキーを調整します。オブジェクトモードで blender_export.py を実行すると poses/ に出力します。編集用の頂点と骨のみ表示します。透明度と表面への追従は出力時に適用します。オブジェクト変換や骨の拡縮、トポロジーの変更は対象外です。
