# 断面データと実行例

Python 3.10+、NumPy、SciPy、Pillow を使用。断面生成、色の取得、PLY 出力はリポジトリ直下の shared/ を参照する。単体導入はリポジトリ直下で `python install_skills.py --target codex --only gs-character-modeling` を実行する。必要な共通モジュールも同梱される。以下のパスはスキル直下からの例。

## レイヤー生成

開口・輪・横筒・貼り模様・端面・四面投影は [形状別の追加手順](surfaces.md) を参照。以下の rows と masks の説明は profile と shell の断面に適用する。

設計 JSON は原画を読んで作る。下記は単位と構造を試すための胴と上着の最小例。

```json
{
  "frame": [100, 400, 380], "step": 1.5, "seed": 7,
  "parts": [
    {"id":"body","layer":"base","bone":"chest","color":"584558",
     "rows":[[100,75,125,-24,24],[150,61,139,-32,34],[210,70,130,-24,24]]},
    {"id":"jacket","layer":"outer","bone":"chest","color":"c24858",
     "rows":[[100,72,128,-27,27],[150,57,143,-36,38],[210,65,135,-30,30]]}
  ]
}
```

- frame は中心 X、接地 Y、正規化する身長のピクセル数。各行は画像 Y、左 X、右 X、背面深度、前面深度。上から順に最低3行。深度は手前が正。出力座標は (X−中心, −深度, 床−Y) / 身長。
- rows の代わりに `"masks":["front-mask.png","side-mask.png"], "heights":[100,150,210], "origin":90, "facing":-1` も使える。黒地に対象部品だけ白。origin は側面画像の深度ゼロの X。左向きは −1、右向きは 1。欠落行や複数区間は分割して再計測する。
- front と back は JSON 相対の RGBA 画像。正面と同じ尺度に合わせ、背面は中心 X で左右反転して対応する原画を用意する。コード側で背面サンプル位置を反転するため二重に反転させない。透明域は color で補う。step はサンプル間隔。細部だけ個別指定できる。
- relief は [中心X,中心Y,横半径,縦半径,突出量] の配列のリスト。半径は正値。顔の横姿はまず rows の前面深度を調整し、鼻など局所だけに使う。部品名と seed がサンプリングを決める。

```sh
python -B scripts/character_layers.py design.json work/base
python -B scripts/character_audit.py work/base
python -B scripts/character_layers.py revised.json work/edit
python -B scripts/character_audit.py work/edit --before work/base --allow jacket
```

出力は static.ply と parts.json。bone は割り当て予定で、静止 PLY に骨やシェイプキーは入らない。開口部、斜めの細長い部品は専用の点群を生成し、同じ座標系に戻してから部品表を組み直す。単一の閉じた断面で空洞や離れた複数の領域を近似しない。

## 顔

目や口を貼る前に、肌の表面から元の目・口の色と線を除く。局所座標から Profile.front(x,y) を再評価して表面に沿わせる。左右の目を分け、閉じる途中で虹彩がまぶたを越えないようマスク。閉眼時は専用の線に寄せる。口は上下縁、口内、必要に応じ歯と舌を別部品にする。横方向を u = −1…1 とし、開口量に max(0,1−u²) の滑らかな重みを掛けて口角を固定。口周辺の肌へ変形を減衰し、閉口時に口内を隠す。正面と真横で中間値も検査する。

## Rig

既存の v1 があればその規約を優先。新規は shared/harmonic_dqs.py の階層とウェイト計算に合わせ、頭・胸・骨盤・左右の肘膝と手足を画像に合わせる。衣装の近接だけで別の手足にウェイトを渡さない。袖口や帯の固定域と揺れる域を分ける。道具の柄や金具は剛体として扱う。

この検査は部品表を持つ拡張版 v1 用。master.ply は little-endian 17 float、rig_skeleton.json は親優先の bones、skin_weights.npz は bone_names と weights、expressions.json は sha256、parts、keys、layers.json は層名から部品番号の配列。表情キーは uint32 の点 ID と float32 の XYZ 差分。別形式の v1 は先に実際のスキーマを確認する。

```sh
python -B scripts/character_audit.py work/new/v1 --before work/old/v1 --allow lips
```

比較は部品別の実データ、所属レイヤー、骨格とウェイト。表情キーは範囲と有限性の検査のみ。表情の見た目と別ファイルの設定変更は別に比較する。

信頼できる既存 runtime を読み込んだ制作スクリプトから、scripts を import パスに加えて次のように呼ぶ。

```python
from joint_stress import stress
tests = [{"bone":"forearm_R", "axis":"X", "angles":[0,0,0,45,0]}]
report = stress(runtime, tests, full=False)
```

例は片側にだけ曲がる関節。実際の軸と角度はモデルの可動域から決める。全関節テストは全ボーンを網羅し full=True とする。中立→許容端→中立→反対端→中立の順で動かし、0 の端は省略する。pose に cloth 引数がある場合は検査中だけ False を渡す。布の検証は通常設定で別に行う。関数は中立と各端の独立ポーズを評価する。moved がゼロの関節、outside が多い関節、p99_by_part が急増する部品を優先して確認。近傍比は同一部品内の点間距離の伸びを表す。重なった布や意図した連動もあるため自動で削除しない。補間中の貫通やほつれは同じカメラと同じ動きで修正前後を見比べる。
