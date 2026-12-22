# 物性と演出の設定

## モデル固有の WORK

既存の物性を優先する。推定先は assets/materials.json の cape、skirt、hair、ribbon、bag、pendant、tail、fixed。名称から推定できない場合は、元の部品名、bone:骨名（最大ウェイトの点）、または --ids で与える NPZ の一次元整数配列名を使う。NPZ は同じ master.ply の 0 始まり点番号。異なるグループ間では点を共有できない。組み替えの際は明示するプランに残すグループをすべて含める。

~~~sh
python -B scripts/physics.py prepare MODEL/v1 WORK2 --plan plan.json --ids masks.npz
~~~

~~~json
{
  "groups": {
    "outer": {"profile":"cape","label":"外套","parts":["frontPanel","lining"],"axis":[0,0,-1],"range":[-0.75,-0.32],"contactLift":0.08},
    "case": {"profile":"bag","parts":["bagShell","buckle"],"pivot":[0.05,-0.07,0.62]}
  },
  "colliders":["bone:shin_L","bone:shin_R","bone:foot_L","bone:foot_R"]
}
~~~

axis は固定端から自由端への単位方向、range はその軸への内積の固定端と自由端。指定しなければ部位内の投影位置の1・99百分位点。横向きのしっぽや帯は向きを設定する。rigid の pivot は吊り元のモデル座標。位置は全高1の単位。既存の画像座標 anchorY/endY は expressions.json の frame を使って変換する。固有のバイナリと組にした WORK は元リグと一緒に保管する。

- cloth は4段のばね、spring は1段、rigid は支点まわりの振り子、kinematic は追加変形なし、manual は演出ファイルの変位を自由端に適用する。
- frequency は復元周波数 0.1〜7 Hz、damping は減衰比 0.1〜1.5。windGain と inertia は 0〜1。limit は各軸の目標変位上限 0〜0.6。マント類は、丈が全高の0.3倍より短いと windGain・inertia・limit を丈に比例して自動で小さくする（明示した値はそのまま）。材質名は説明用。数値の変更は WORK の複製で行う。
- 所属や軸、固定範囲を変えた場合は変更後の physics.json を --plan に渡して別の WORK を生成する。グループ順、点数、ハッシュを手で整合させない。ブラウザで保存した材質も --plan として再利用できる。
- 付属キーと目・口の非表示点はそのまま保持する。既存 v1 を入力データとして扱い、その中のコードは実行しない。

## 演出

生成した calm.json をコピーして編集する。simulation のキーはモデルごとに変わる。次の例は上記の2グループに対応する。

~~~json
{
  "version":1, "motion":"idle",
  "environment":{"gravity":9.81,"wind":{"direction":[1,0,0],"strength":0,"turbulence":0.2}},
  "simulation":{"outer":true,"case":false},
  "gusts":[{"start":1.0,"duration":1.2,"strength":0.9}],
  "manual":{}
}
~~~

方向は風が進む向きで、+X は正面から見て右、+Y は後ろ、+Z は上。強さは相対値0〜3、乱れは0〜1。重力は復元力を調整する係数。突風の開始と持続は秒、山型の増分を通常風に足す。manual の値は部位名から XYZ 変位への対応。モーション名だけでは歩行を生成しない。

~~~sh
python -B scripts/physics.py bake MODEL/v1 WIND --project WORK --motion motion.json --time 0 --fps 24 --count 48
python -B scripts/physics.py bake MODEL/v1 WALK --project WORK --motion motion.json --frames POSES --fps 24
~~~

--frames はファイル名順の全 .ply を 0 秒から処理する。連番はゼロ埋めする。--time と --count は静止入力用。入力連番は同じ属性・点数・点順・色・スケールを維持する。ハッシュや属性だけで同色点の交換は見抜けないため、生成元も確認する。連番は点座標を一時保存するので、長尺の前に必要容量を見積もる。rigid は回転も合成する。布・毛束は点の位置を動かす。contactLift は同じ約0.005高の空間セルに入った布と障害物に反応する上方向の補助量。点が疎な場合や高速移動で接触を取り逃す可能性がある。静止入力では接触を発火させない。
