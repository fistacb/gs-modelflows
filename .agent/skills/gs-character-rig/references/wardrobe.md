# 着せ替え

新規では生成前に gs-character-modeling の intent.json で着脱単位と重なりを決める。生成された同じ版の design.json と plan.json を使い、素体1つと、別ファイルの衣服・髪・アクセサリーに分ける。どの服を着せても、素体の点と骨は1点も変わらない。

例の部品名と数値は書き方の見本。写さず、自分の設計に合わせる。

```sh
python scripts/wardrobe.py split WORK/design.json WORK/plan.json SET
python scripts/wardrobe.py dress SET/body_only.json OUT_BODY
python scripts/wardrobe.py dress SET/outfit.json OUT --compare OUT_BODY
python scripts/wardrobe.py move OUT
python scripts/wardrobe.py fit OWNER_SET/clothes.json WEARER_SET/hair.json SWAP
```

- `split` は、設計を `base.json`、`items/*.json`、`outfit.json` に分ける。原画から投影した色は部品ごとに `colors/` へ焼き付けるので、分けた後も柄が残る。焼き付けた部品の形と `step` は変えられない。変えるときは元の設計を直して分け直す。
- `dress` は、素体と選んだアイテムを合成し、**立ち姿だけで**検査する。OUT/preview.png は、45度ずつ回した8方向。終了コード0かつ `wardrobe.json` の `status` が `passed` のものだけ採用する。`--compare` は、前の出力と素体・骨が1点も変わっていないかを確かめる。
- `fit` は、別のキャラの服を、着る側の体に合わせて SWAP に書き出す。下の「別のキャラの服を着せる」を読む。
- 服の影は焼き付けず、`dress` のたびに計算し直す。服に隠れて絵に無い素体の面は、見える所から離れるにつれて部品の `color` に戻る。そのため `color` には、影でない明るい所を絵で測って書く。
- 腕や脚を曲げたときの検査は、着せ替えの合否に入れない。リグを頼まれたときに、下の「動かして検査する」で行う。
- `reference` と `structure` は1体を作るときの確認用なので、分けた設計には残らない。

## 手順

**各組み合わせの検査は1回ずつ実行して結果を報告する。不合格（`problems`）が出ても、自発的に `plan.json` や設計を直して `split`/`dress` をやり直さない。**

1. **plan.json を書く。** 素体の部品は書かない。残った部品が素体になる。clothes・hair・accessory を、一緒に着脱するまとまりごとにアイテムにする。order は身体に近い順。covers には、その下に隠れる部品を書く。
2. **`split` する。**
3. **素体だけを着せずに見る。** outfit.json を写して items を空にした body_only.json を作り、`dress` する。穴や段差は報告する。作り直すのは、ユーザーに指示されたときだけ。分けた後のファイルで素体を直さない。
4. **元の服を着せて検査する。** `dress --compare OUT_BODY`。problems は、下の表の直し方を添えて報告する。直すのは、ユーザーに指示されたときだけ。
5. **一部だけ着せて検査する。** 上着を脱いだ組み合わせなど、使う予定の組み合わせを全部 `dress` する。どの組み合わせも、preview.png の8方向を全部見る。
6. **2着目以降を足す。** 原画から作る服は、同じ素体の設計に足してから split する。原画のない単色の服は `items/` に直接書いてよい。どちらも素体は変えない。

## 別のキャラの服を着せる

両方のキャラを、それぞれの原画から作って `split` し、`dress` に合格させてから行う。

1. 服の持ち主の outfit.json を写し、items に移す服だけを残した clothes.json を作る。
2. 着る側の outfit.json を写し、items に着たままの物（髪など）だけを残した hair.json を作る。同じ形で body_only.json も作り、`dress` しておく。
3. `fit` する。服の測定値を、骨に沿った位置と、体の表面からの距離を保って、着る側の体へ移す。着る側の素体は変わらない。
4. `dress SWAP/outfit.json OUT --compare OUT_BODY` で検査し、preview.png の8方向を、服の持ち主の原画と見比べる。

髪に載る帽子やゴーグルを移すには、両方の plan.json で、髪のアイテムに同じ名前の provides を書く。例 `"provides":{"hair":"hair_base"}`。

## アイテム

```json
{
  "id":"coat","slots":["top","shoulders"],"order":20,
  "parts":[{"id":"coat","bone":"chest","layer":"outer","color":"RRGGBB","rows":[[100,170,230,-30,30],[200,160,240,-40,40],[300,150,250,-50,50]]}],
  "covers":{"coat":["torso","waist","thigh_*"]},
  "provides":{"torso":"coat"},
  "rig":{"bindings":{"coat":{"bones":["chest","thigh_R","thigh_L"],"blend":0.05,"follow":0.5}}}
}
```

| 項目 | 内容 |
| --- | --- |
| slots | 占める場所。同じ slot の2着はエラー |
| order | 重ねる順。小さいほど内側 |
| covers | 服の部品ごとに、その下に隠れるはずの部品。どちらも `*` 可。値は部品名リスト `["a","b"]` か、高さ限定の `{"parts":["head"],"y":[上端,下端]}` のどちらか（混在不可）。何も覆わない小物は `{}` |
| hides | 着たら外す素体の部品（帽子の下の髪など）。ある骨の部品を全部は外せない |
| provides | 帯や紐が沿う面。帯の host を `@torso` と書くと、いま着ている一番外側の面に沿う。素体側にも同じ名前を base.json の provides に書く |
| ignore | 服の部品ごとに、貫通していてよい部品（帽子から出る髪など）。どちらも `*` 可。画像で見てから書く |
| look、looks | アイテム全体の質感。書き方は gs-character-modeling と同じ |
| rig | bindings と physics だけ。骨は足せない |

plan.json は `{"アイテム名":{"slots":…,"order":…,"parts":["shirt","sleeve_*"],"covers":…}}`。parts に部品IDを並べ、残った部品が素体になる。

- 袖は `["upper_arm_L","forearm_L"]`、長ズボンは `["thigh_L","shin_L"]` に bindings する。膝や肘で部品を分けると、曲げたときに割れる。
- 鞄、金具、杖、鎧など硬い物は bindings を書かない。1本の骨について形を保って動く。曲げるのは布だけにする。
- 曲がる布の上に載る物は、布に付ける。`"bindings":{"plate":{"on":"skirt","stiff":true},"ribbon":{"on":"skirt"}}`。on は下の布と同じ動きになる指定で、bones・blend・follow の代わりに書く。stiff を足すと、形を保ったまま布の動きに付いていく（バックル、記章、鎧の板）。腰をぐるりと囲む板や帯には stiff を付けない。
- 裾は `["chest","thigh_R","thigh_L"]` に結び、follow で脚に付いていく割合（0〜1）を決める。1だと裾がめくれ、0だと膝が突き抜ける。合う値は脚の太さと丈で変わるので、離れた値を2〜3個同時に試し、合格した中で一番小さい値を使う。すねまで届く長い裾は、bones にすねも足し、`"follow":{"thigh_R":a,"thigh_L":a,"shin_R":b,"shin_L":b}` のように骨ごとに書き、同じやり方で a と b を決める。腿だけだと、後ろへ蹴った足が裾を突き抜ける。すねの割合が低いと、残りが腰に渡って膝下の布が置き去りになる。follow は先頭以外の骨に渡す割合。残りは書かなかった骨のうち近いものへ渡る。
- タイツや手袋のように体に沿う服は、素体の腿とすねにも服と同じ bones と blend を base の rig.bindings で書く。同じ位置の点が同じように曲がるので、膝から肌が出ない。

## 動かして検査する（リグを頼まれたとき）

```sh
python scripts/wardrobe.py move OUT
```

着せ替えで合格した OUT を、腕の上げ下げ、ひじ、大股、しゃがみ、ひねりの6つの姿勢に曲げて検査する。結果は OUT/movement.json。bindings、blend、follow は、この検査で合わせる。値を直したら、もう一度 `dress` してから `move` する。

## problems の読み方

rest は `dress`、ほかの姿勢は `move` で出る。

| 表示 | 直し方 |
| --- | --- |
| rest: A shows through B | 静止時に A が B の外へ出て、外から見えている。B を広げるか A を細くする |
| step: A is pulled apart | 大股で布の粒が離れ、縞に透ける。blend を上げる。上げると脚が沈むなら blend は戻し、脚の間だけ設計の dense で粒を密にする。布に載る細い垂れは step を小さくして overlap を上げる |
| squat: A shows through B | そのポーズで突き抜ける。bindings、blend、follow を直す。足りなければ B を広げる |
| squat: P disappears under B | 布 B に載っている飾りや板 P が、ポーズを取ると布の中へ沈む。P の bindings を `{"on":"B"}` にする |
| squat: B sinks into A | 曲げた膝などが裾の布をのみ込んでいる。follow を上げる。合格と不合格の値の間を半分ずつ詰める |
| unmeasured | 照合できていない。covers の部品名、y、位置を直す。未測定は合格にならない |
| unlisted | covers に書き忘れた素体の部品が B を貫いている。covers に足すか、意図したものなら ignore |
| unlisted: A bends with B | A を B の骨にも結び付けたのに、covers に B が無い（タイツの腿だけ書いて、すねを忘れたなど）。covers に足す |

突き抜けは、24方向から見て実際に見える点だけを数える。別の服に隠れた貫通や、原画で服・髪の外に見えている素体（髪の下から出る顔、指の出る手袋の指など）は問題にしない。検査が見るのは covers に書いた組と、書き忘れた素体の部品。アイテム同士（ポーチと裾など）の干渉、色、似合うかどうかは見ない。preview.png を目で確認する。
