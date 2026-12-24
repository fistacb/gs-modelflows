# 着せ替え

素体1つに、別ファイルの衣装・小物を重ねる。使うコマンドは split と dress の2つ。どの服を着せても、素体の点と骨は1点も変わらない。

```sh
python scripts/wardrobe.py split full.json plan.json SET
python scripts/wardrobe.py dress SET/outfit.json OUT
python scripts/wardrobe.py dress SET/rain.json OUT2 --compare OUT
```

- split は着衣の完成設計を base.json、items/*.json、outfit.json に分ける。1着目はこれで作る。原画を投影した設計（projection）は、投影した色を部品ごとに colors/ へ焼き付けてから分ける。焼き付けた部品の形や step は変えられないので、変えるときは元の設計を直して分け直す。服の影は焼き付けず、dress のたびに計算し直す。服に隠れて絵に無い素体の面は、見える所から離れるにつれて部品の color に戻る。そのため color は、影でない明るい所を絵で測って書く。reference は完成設計の確認用なので、分けた設計には残らない。
- dress は設計を合成し、リグまで作り、検査する。終了コード0かつ wardrobe.json の status が passed のものだけ採用する。--compare は前の出力と素体・骨が同じか確かめる。

## 手順

1. 完成設計に、服の下の素体（首・胴・腰・上腕・前腕・手・腿・脛・足・頭頂の髪）を足す。服より細くし、関節では隣の部品と重ねる。骨は素体だけが決めるので、服が使う骨には必ず素体の部品を置く。
2. plan.json を書いて split する。素体だけの構成（items を空にした outfit）も dress し、preview.png で裸の素体に穴や段差がないか見る。
3. dress して problems を1件ずつ直す。
4. 2着目以降は items に1ファイル書き足し、outfit の items に並べる。素体は編集しない。

## アイテム

```json
{
  "id":"raincoat","slots":["top","shoulders"],"order":20,
  "parts":[{"id":"raincoat","bone":"chest","layer":"outer","color":"f2c230","rows":[[126,216,274,-26,27],[200,191,299,-39,43],[246,179,311,-46,52]]}],
  "covers":{"raincoat":["torso_base","body_waist","body_hips","leg_upper_*"]},
  "provides":{"torso":"raincoat"},
  "rig":{"bindings":{"raincoat":{"bones":["chest","thigh_R","thigh_L"],"blend":0.045,"follow":0.38}}}
}
```

| 項目 | 内容 |
| --- | --- |
| slots | 占める場所。同じ slot の2着はエラー |
| order | 重ねる順。小さいほど内側 |
| covers | 服の部品ごとに、その下に隠れるはずの部品。どちらも `*` 可。一部の高さだけなら `{"parts":["head"],"y":[34,56]}`。何も覆わない小物は `{}` |
| hides | 着たら外す素体の部品（帽子の下の髪など）。ある骨の部品を全部は外せない |
| provides | 帯や紐が沿う面。帯の host を `@torso` と書くと、いま着ている一番外側の面に沿う。素体側にも同じ名前を base.json の provides に書く |
| ignore | 服の部品ごとに、貫通していてよい部品（帽子から出る髪など）。どちらも `*` 可。画像で見てから書く |
| look、looks | アイテム全体の質感。書き方は gs-character-modeling と同じ |
| rig | bindings と physics だけ。骨は足せない |

plan.json は `{"アイテム名":{"slots":…,"order":…,"parts":["sweater","sleeve_*"],"covers":…}}`。parts に部品IDを並べ、残った部品が素体になる。

- 袖は `["upper_arm_L","forearm_L"]`、長ズボンは `["thigh_L","shin_L"]` に bindings する。膝や肘で部品を分けると、曲げたときに割れる。
- 鞄、金具、杖、鎧など硬い物は bindings を書かない。1本の骨について形を保って動く。曲げるのは布だけにする。
- 曲がる布の上に載る物は、布に付ける。`"bindings":{"plate":{"on":"kilt","stiff":true},"tasset":{"on":"kilt"}}`。on は下の布と同じ動きになる指定で、bones・blend・follow の代わりに書く。stiff を足すと、形を保ったまま布の動きに付いていく（バックル、記章、鎧の板）。腰をぐるりと囲む板や帯には stiff を付けない。
- 裾は `["chest","thigh_R","thigh_L"]` に follow 0.3〜0.4。1だと裾がめくれ、0だと膝が突き抜ける。太い脚に短い腰布が沿うときは、この範囲では太ももが抜けるので 0.9 前後まで要る。値を2〜3個同時に試し、合格した中で一番小さい値を使う。すねまで届く長い裾は、bones にすねも足し、`"follow":{"thigh_R":0.75,"thigh_L":0.75,"shin_R":0.9,"shin_L":0.9}` のように書く。腿だけだと、後ろへ蹴った足が裾を突き抜ける。すねの割合が低いと、残りが腰に渡って膝下の布が置き去りになる。follow は先頭以外の骨に渡す割合。`{"thigh_R":0.25,"thigh_L":0.25}` のように骨ごとにも書ける。残りは書かなかった骨のうち近いものへ渡る。
- タイツや手袋のように体に沿う服は、素体の腿とすねにも服と同じ bones と blend を base の rig.bindings で書く。同じ位置の点が同じように曲がるので、膝から肌が出ない。
- 合格しても、step と squat を絵で見る。

## problems の読み方

| 表示 | 直し方 |
| --- | --- |
| rest: A shows through B | 静止時に A が B の外へ出て、外から見えている。B を広げるか A を細くする |
| step: A is pulled apart | 大股で布の粒が離れ、縞に透ける。blend を上げる。上げると脚が沈むなら blend は戻し、脚の間だけ設計の dense で粒を密にする。布に載る細い垂れは step を小さくして overlap を上げる |
| squat: A shows through B | そのポーズで突き抜ける。bindings、blend、follow を直す。足りなければ B を広げる |
| squat: P disappears under B | 布 B に載っている飾りや板 P が、ポーズを取ると布の中へ沈む。P の bindings を `{"on":"B"}` にする |
| squat: B sinks into A | 曲げた膝などが裾の布をのみ込んでいる。follow を 0.05 ずつ上げる |
| unmeasured | 照合できていない。covers の部品名、y、位置を直す。未測定は合格にならない |
| unlisted | covers に書き忘れた素体の部品が B を貫いている。covers に足すか、意図したものなら ignore |
| unlisted: A bends with B | A を B の骨にも結び付けたのに、covers に B が無い（タイツの腿だけ書いて、すねを忘れたなど）。covers に足す |

突き抜けは、24方向から見て実際に見える点だけを数える。別の服に隠れた貫通は問題にしない。検査が見るのは covers に書いた組と、書き忘れた素体の部品。アイテム同士（ポーチと裾など）の干渉、色、似合うかどうかは見ない。preview.png とポーズ画像を目で確認する。ポーズは wardrobe.py の POSES にある6種。
