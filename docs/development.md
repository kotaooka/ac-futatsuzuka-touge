# 開発の手順

## 用意するもの

- Windows、Python 3.11 以上、[uv](https://docs.astral.sh/uv/)
- Assetto Corsa と Custom Shaders Patch（確かめるとき）

```powershell
uv sync
```

## 元データ

`cache/` に置く。リポジトリには入れない。

```powershell
uv run python tools/make.py data
```

取得するファイルの一覧だけを出し、何もダウンロードしない。配布元の[規約](https://gic-tokyo.s3.ap-northeast-1.amazonaws.com/2023/dig/doc/license.pdf)に同意したら `--agree` を付けて取得する。

- 途中で切れたら、足りない図郭の番号を出して止まる。もう一度実行すると、済んだファイルは飛ばす
- 送るのは図郭の番号と座標の範囲だけ

| 置き場所 | 中身 |
|---|---|
| `cache/grd25`、`cache/grd50` | 標高 0.25 m、0.5 m（41 図郭、約 0.25 GB） |
| `cache/ortho` | 航空写真（41 図郭、約 0.26 GB） |
| `cache/lp` | 点群 LAS（道が通る 26 図郭、約 5.5 GB） |
| `cache/osm.json` | OpenStreetMap |
| `cache/cc0`、`cache/fonts` | 質感の写真素材（Poly Haven、CC0）と書体（OFL） |
| `cache/branches` | 草の絵 `grass.png`（和田峠の `tools/blender/` で作ったもの。`ac-wada-touge` の `cache/branches` から写す）、針葉樹の枝 `cedar_a`・`cedar_b`、茂み `clump_0`〜`3`、枝先 `sprig_0`〜`3`、斜面をはう葉 `patch_0`〜`3`、広葉樹の枝 `bough_0`〜`3`、生け垣の表面 `mat_0` と小枝 `tuft_0`〜`3`、遠くの木の絵 `far_conifer`・`far_leafy` |
| `cache/gsi10` | 国土地理院の標高タイル。`track` を作るときに足りない分だけ取得する |
| `cache/top_*.npy` | 点群から作った、木の上の面の高さ |

```powershell
uv run python tools/make.py assets
```

質感の素材、電柱と金網の 3D 部品（どちらも Poly Haven、CC0）、書体を取得する。3D 部品が無いときは簡単な形の腕金で作る。すでにあるファイルはダウンロードしない。

葉と遠くの木の絵は Blender で作る。針葉樹の枝は和田峠のものを写す。広葉樹・低木・生け垣の葉は、枝に葉を立体に付けて上から光を当てた絵で、`blender -b -P tools/blender/shrubs.py -- <出力フォルダ> <葉の写真のフォルダ> <絵の名前>` で 1 枚ずつ描く（葉の写真は ambientCG の `LeafSet014`・`022`・`024`）。葉の色は `looks.py` の `BOUGH`・`SHRUB`・`HEDGE`。`trees.py` か葉の絵を変えたら、遠くの木を作り直して `cache/tiles/looks_*.pkl` を消す。

```powershell
uv run python tools/far_trees.py "C:/Program Files/Blender Foundation/Blender 5.3/blender.exe"
```

## 作る

```powershell
uv run python tools/make.py road
```

センターラインと左右の白線は、東京都の航空写真と点群の反射から読み取った値（`data/lanes.csv`。追跡したセンターラインからの位置、左が正、m）をなめらかにつなぐ。舗装はその 0.4 m 外まで。センターラインの種類は `data/centreline.csv`。交差点の舗装の輪郭は `data/junctions.json`（原点からの東・北、m。Y 字路は白線の約 0.35 m 外）。脇道とつながる辺は、脇道の端（道に直角）に合わせ、2 cm 重ねて両脇を 5 cm 広げる。舗装の間に地面が出ないようにするため。脇道の始まりの 3 m は、交差点の舗装の高さへなめらかに上げて段をなくす（`land.joined`）。脇道の下で交差点の縁に接する地面の三角形は描かない（`build.under_joint`）。T 字路の東西の脇道は、センターラインの位置（`land.MIDDLES`、始まりからの m と中心から左への m）と赤く塗る範囲（`land.REDS`。`None` はセンターラインの際、`"edge"` は白線の際）を航空写真に合わせる。

```powershell
uv run python tools/make.py track --install
```

コースを `build/` に書き出し、環境変数 `AC_GAME` のフォルダへ入れる。ゲームが動いている、`AC_GAME` が無い、図郭が足りないときは、作り始める前に止まる。入れるときは、写し終えてから前のコースと入れ替える。路面と地面の絵は 102.4 m 四方ごとに塗って `cache/tiles` に残す。塗り方・線・道・`data/surface.csv` か、その四角の下の地形が変わったときだけ塗り直す（3 分ほど。塗り直しが無ければ 1〜2 分）。`cache/tiles` は消してよい。

3 つの地区（二ツ塚峠、秋川街道、1 周の道）は別々のプロセスで同時に作る。秋川街道と 1 周の道は、できた形を `cache/areas` に残し、その地区の表・プログラム・元データ・隣の地面がどれも変わっていなければ使い回す（`branch.stamp` が全部の中身から決めた名前で見分ける）。`cache/areas` は消してよい。

- `data/surface.csv`：赤い舗装（`red` は補修跡の上から塗られた車線全体の赤、`red_cut` は補修跡が赤を切っている区間。どちらも白線からセンターラインの際まで）、横断する補修跡（`across`）、縦の補修跡（`trench`）。`trench` の位置は「`s:中心からの m`」で、左が正
- `data/roadside.csv`：道ばたの物。`start`・`end` は `s`、`side` は下り方向で見た側、`offsets` は舗装の縁から外への m を区間に等間隔で並べたもの。`certainty` は「確認」（点群や航空写真で位置が分かる）か「推定位置」（走行動画から。数 m ずれうる）。`thicket` は `offsets`（「内の端;外の端」）の間の斜面に地面に沿って高さ 1.7 m ほどの茂みを、`ivy` は路肩に高さ 0.25 m ほどの低いつる草を置く（どちらも生け垣の作りを使う。茂みには生け垣と同じ当たりがあり、つる草には無い）
- `data/roadside.csv` のうち `gutter`（`plain`・`lid`・`grate`）・`kerb`（`style` は高さ m）・`wall`・`frame`（`offsets` は「すその端;上の端」。`wall` の足もとは面の傾きのまま前へ延ばして地面に潜らせる）・`flags`・`tallnet`・`sheet`・`banner` は `src/futatsuzuka/verge.py` が作る。側溝（`1GUTTER_`）と縁石（`1KERB_`）は上を向いた面だけを走れる面にする。マンホール（`1MANHOLE_`、`marks.csv` の `manhole`）と道を横切る継ぎ目（`1SEAM_`、`surface.csv` の `across` の両側 0.4 m）は `verge.bumps` が路面の少し上に見えない面として置き、段差と振動を出す。高さは `verge.RIM_HIGH`・`LID_HIGH`・`SEAM_HIGH`
- `data/marks.csv`：路面の印。`manhole` と `chevron` の `points` は「`s`:中心から左への m」（`chevron` は続けて「:片側の幅:奥行き」を書ける。省くと 0.75 m と 1 m。くの字は黄線と左の白線の中央に置き、両側に 0.2 m ほどあける。`tests/test_yard.py` が実測の線と比べて確かめる）、`crosswalk`・`line`・`curve`・`arrow` は原点からの「東:北」。`line` は点を直線でつなぎ（ゼブラの枠など角のある線）、`curve` は点を全部通る滑らかな曲線にする（交差点の縁の線や中央線など曲がる線。`verge.smooth`）。`arrow` は直進、`arrow_right` は右折、`arrow_straight_left` は直進と左折の矢印で、点は「根元;先」（長さ 5 m）。形は、道路標識、区画線及び道路標示に関する命令の別表第六「進行方向（204）」と、KICTEC の「進行方向別通行区分（110）」の図に合わせる（`verge.outline` が輪郭を返す）。軸の幅は 0.15 m、直進の頭は長さ 2.5 m・幅 0.45 m。右折は、軸の先を右へ曲げて首にし、平たい三角の頭につなぐ。頭は、長い辺（2.2 m）を軸の右 0.15 m に進む向きと平行に置き、とがった角を右へ 0.55 m 出す。首の外側は半径 0.3 m、内側は半径 0.15 m の弧にする。直進と左折は、直進の頭を長さ 2.2 m にする。根元から 0.3〜2.5 m の左に右折と同じ形の頭を左右逆に置き、斜めの首で軸とつなぐ。輪郭は三角形に分け、路面に沿うよう 0.4 m より細かく割る。`bar` はゼブラの太い線で、点で囲んだ多角形をそのまま塗る。両端の角は枠の線（黄色い中央線はその縁）か、つながる隣の線の上に置く（`tests/test_kayakubo.py` が確かめる）。`navi`（自転車マーク）は「後ろ;前」で、白線・黄線・縁石・側溝から離して置く（同じテストが確かめる）。`area` は点で囲んだ多角形を塗る（東から入る 2 車線と西へ出る車線の赤い舗装は `road_red`、山の音の家の入口の緑の舗装は `road_green`、Y 字路の北の縁の明るいコンクリートの帯は `road_pale`）。`text_止まれ` は文字を縦に、`across_止まれ` は横に並べて白で塗る。点は「読む人の足もと;頭の先」、`width` は文字の幅（横書きは全体の幅）。字形は書体から起こした白い面で、テクスチャは使わない（`verge.letters`）。T 字路の東西の車線には、航空写真のとおり矢印を 2 組ずつ（交差点の近くと、その 9〜13 m 手前）描く。白線より少し低く置き、路面に沿うよう 0.4 m の網目にする。交差点の線は、交差点の舗装の輪郭（`junctions.json`）から線の幅の半分より 5 cm 以上内側に引く
- 看板の文字は `src/futatsuzuka/signboards.py`。施設名は実名を使わず、`HALL`・`CEMETERY` などに決めたもじりの名前だけを書く。電話番号と実在の団体名は入れない
- 根拠に「ストリートビュー（見るだけ）」とある物は、見て有無と文字を確かめただけで、位置は目測。画像は保存しない
- `data/structures.csv`：交差点の信号・建物・門・高いフェンスなど、道からの距離で書けない物。`points` は原点からの「東:北」（m）で、建物は「東:北:屋根の標高」。`base` は建物の床の標高、`high` は地面からの高さ（`hip` だけは棟の標高）、`facing` は向く方角（北 0、東 90）。`rail` は点を並べた向きの左側が表

  - `notice`（看板。`high` は板の下端の高さ、大きさは `structures.NOTICES`。`flag_*` は 1 本の竿に付けたのぼり旗、`HUNG` は建物側の 1 本柱から道側へ張り出す板、`TURNED` は裏の矢印を逆にした別の絵 `<様式>_back` を使う）、`monument`（石の銘板）、`column`（石の門柱）、`barricade`（A 型のバリケード。点ごとに 1 台、間にコーン。`facing` は表の向き）、`pillar`（緑の角柱の門柱。`high` は高さ。門扉は `gate` で、閉じた形も開いた形も両端の点で書く）
  - `ditch`（コンクリートの溝。`points` は溝の中心、`high` は内側の幅。底と縁の高さは測量の標高から取り、`yard.shelves`・`yard.dug` が地面を溝の外まで切り下げる。測量に写った穴が溝より広い所は `yard.mended` が縁の高さまで埋める。まわりの柵は溝の外形 `yard.outline` の外に置く。`net` の支柱は折れ角に必ず 1 本立つ）、`mound`（刈り込んだ植え込み。`points` は中心、`base` は幅、`high` は高さ）。作りは `yard.py`
  - 建物の壁を `prefab`（帯付きは `prefab_blue`）にすると、パネルの継ぎ目・引き違い窓・ドア・薄い軒のあるプレハブ小屋になる。床から屋根まで 3.6 m を超えると 2 階建て。ドアは `facing` の側に付く
  - 点群の無い所の建物は高さを目測で書く。ほかに `graves`（墓石の列）、`solar`（太陽光パネル）、`retaining`（石積み。背後の地面より高くは積まない）
- `data/structures.csv` の `logs`（丸太の山。`style` は「長さx幅」、`high` は高さ、`facing` は長い辺に直角の向き）・`crate`（赤い枠の木の箱。`base` は幅）・`cones`（コーンの列）・`stand`（町の案内板）は `lumber.py`、`sill`（車の出入り口の低い縁石と側溝。`high` は段の高さ）は `forecourt.py`、`ivy`（柵にからむツタ。`base` は幅）は `yard.py` が作る
- 航空写真を地面に貼るとき、青い屋根やシートの色は土の色に置き換える（`land.summer`）
- `data/structures.csv` の `closure`：通行止めのコーンの列。看板は道路工事で使う置き型（折りたたみ脚と重しの土のう）で、地面には挿さない。緑の鉄枠の「車両通行止」（`closing.iron`）と青い樹脂枠の「工事中」（`closing.resin`）を置き、`style` に `right` か `left` を書くと、山形の矢印板（`closing.folded`）をその向きで足す。コーンの間が 4 つ以上ある列には工事の案内板も付く。文面と会社名は架空。`points` は列の両端、`facing` は看板の表が向く方角。交差点の舗装の外に置き、T 字路の東西は 2 組目の矢印より先に置く。看板の絵は `signboards.closed`、作りは `closing.py`
- `data/structures.csv` の `chain`：白い柱に鎖を渡した車止め。工場や駐車場など敷地の入口に使う（道の先を閉じる `closure` は置かない）。`high` は柱の高さ
- `data/structures.csv` の `apron`：地面に重ねて敷くコンクリートや溝のふた。見える面は地面より 3〜6 cm 高いので、同じ高さの走る面（`1ROAD_DECK`、見えない）を `forecourt.treads` が一緒に作る。これが無いとタイヤが埋まる
- `data/paved.csv`：コースの先に続く道（`road`、点は「東:北:幅」）と駐車場など（輪郭の「東:北」）。`lot` はアスファルト、`gravel` は砂利（材質 `gravel`、当たりは `1ROAD_GRAVEL`）、`concrete` はコンクリートの敷地（材質 `yard_concrete`、当たりは `1ROAD_CONCRETE`）、`field` は畑（材質 `soil`、当たりは `1ROAD_SOIL`）、`walkway` は縁石で `land.KERB`（0.15 m）高くした歩道（上面と縁の面、当たりは `1ROAD_WALK`）。施設の入口は、コースの縁まで `lot` か `gravel` を伸ばしてつなぎ、入口にかかる沿道の物（ガードレール・生け垣・縁石）は入口の `s` を外して置く

### 建物の床と玄関

`data/rivers.csv` は川の線（位置・水面の高さ・幅）。線は OpenStreetMap で探し、水面は標高データから読んだ。`river.py` が地形を川の形に掘り、水面・川底・石を作る。`gorge.py` は、標高データで土手のように埋まっている橋（`bridge` と `deck`）の下をくり抜き、橋台を足す。舗装の形（交差点・歩道・敷地）の所は掘らない。水面の材質 `water` は CSP の `WATER` で映り込みを付ける。CSP が無くても色だけの水面になる。

秋川街道と 1 周の道の建物は、`structures.csv` の `base` をそのまま使わない。点群から出した値は地面の一番低い所より下で、玄関が埋まるため。`floors.py` が読み込みのときに次の順で決める。

- 床：建物の周りの地面の一番高い所。ただし、一番低い所から 1 m まで、軒から 2.3 m 下まで
- 床より高い地面は、壁から 0.7 m まで床の高さに削り、その外は 45 度で元の地面へ戻す。道と歩道は削らない
- 玄関：向きの側の壁で、地面との差が一番小さい所に置き、低ければ段を付ける。壁が低い、隣の建物でふさがるなどで置けない家には付けない（秋川街道で 23 軒）

`tests/test_floors.py` が全部の建物で、埋まりとドアの高さを確かめる。峠の建物は手で合わせてあるので、この処理は通さない。

舗装した敷地（`apron`）と給油所の建物（`office`）には、草・低木・木を植えない（`structures.yards` の輪郭を `build.scenery` に渡す）。沿道の生け垣の両側の裾は、下の地面まで（2.6 m まで）伸ばす。

### 建物の付属物と法枠

- `data/structures.csv` の `services`：壁の下の出っ張りに並ぶ室外機・排気ダクトと、壁の縦の溝。`points` は出っ張りの前面の線、`base` は上面の高さ、`high` は溝の下端の高さ
- `data/roadside.csv` の `frame`：法枠。`offsets` の幅を 1.1 m ごとに割って段にし、道に沿って 2 m ごとに柱を立てる。交点にアンカーの金具、升目の中は吹き付けと落ち葉（`face_frame`）。斜面がゆるい所では枠を付けない。つると低い木は舗装の縁から `build.BARE` より外に生やす。足もとには `verge.benched` で低い帯を作り、電柱と標識はそこに立てる（枠や石垣の縁から 0.3 m 以上離れていることをテストで確かめる）

### 窓と夜の窓明かり

窓は `facade.py` が 1 枚ずつ立体で作る（枠・さん・下枠、`brown` はひさし付き）。種類ごとの幅や枠は `facade.KINDS`。昼のガラス（`window_pane`）はカーテン・ブラインド・暗い室内の 8 種の絵から選び、夜に明かりがつく窓だけ `window_glow` の板にする。地面の下や隣の建物に埋まる所には窓を付けない。どの窓に付けるかは建物ごとに決まった乱数で、4 割ほど（`facade.LIT`）。昼はガラスと同じ色で、夜だけ CSP が光らせる。

家の小さな部品（雨戸の戸袋、面格子、手すり、ベランダ、玄関のひさし、床下の換気口、メーター、プロパンの瓶、アンテナ、太陽光パネル、上下で違う壁、胴差し）は `dwelling.py` が作る。どれを付けるかは建物ごとに決まった乱数で、`houses.dressing` が窓や玄関とぶつからないように決める。実物の家の細部を写したものではない。小さい部品は離れると描かない（`build.SEEN` の `fine_*`）。

### 信号機

車用の灯器（`structures.signal`）は横長の箱に丸いレンズ 3 つ（左から青・黄・赤、`LENS_GAP` 間隔）、上半分を覆うひさし、裏のリブ、腕に留める帯と金具で作る。レンズは色と役割ごとに別の材質 `signal_<色>_<on|off|flash>` にし、`style` が `go` なら青が on・黄が flash、`stop` なら赤が on になる。レンズの絵（`looks.lens`）は LED の粒を並べたもので、on だけが明るい。歩行者用（`walk`）は柱から横へ出した腕に縦長の灯器を吊り、柱と灯器の間に縦長の「押ボタン式」の板を付ける（二ツ塚の交差点の形）。

門（`gate`）は `style` が空なら縦の格子の鉄の門、`mesh` なら緑の枠に金網を張った引き戸、`slats` なら茶色の縦格子の扉や柵、`green` なら真ん中に柱のある 2 枚の緑の格子の門にする。門柱（`gatepost`）は四角いコンクリートの柱で、上に灯りを 2 つ付け、`style` の表札を道の側の面に貼る。置き型の柵（`movable`）は 2 点の間に錆びた H 形鋼の台・白い短い支柱・波形の白いビーム（両端に角の丸い袖）を置き、長さが 3 m を超えると支柱を 3 本にする。`style` が `left`・`right` なら端に矢羽根の板を立てる。金網（`net`）は `style` を `barbed` にすると、柱の先を線の右へ曲げて有刺鉄線を 3 本張る。視線誘導の柱（`delineator`）は点ごとに 1 本立て、`style` が空なら橙に白帯、`white` なら白に橙帯にする。単独の縁石（`kerbstone`）は舗装の上に置く低い段で、両端を斜めに下げる。

信号の切り替わりは `traffic.py` が決める。`style` の `plan_<系統>`（`t` 二ツ塚、`k` かやくぼ、`a`・`b` そのほか。隣どうしで時刻をずらす）と、`go`（主な道）か `stop`（脇道）かの組ごとに、レンズを 1 つずつ別の材質 `signal_<系統>_<m|s>_<レンズ>` に分ける。`timing` が系統ごとの切り替わりの時刻、`spans` がレンズごとの点く時間、CSP の条件の `FLASHING_LUT` がその写し。昼は `ksAmbient`、夜は `ksEmissive` を切り替える。二ツ塚だけは夜の周期を止め、黄と赤を 1.3 Hz で点滅させて歩行者用を消す（実物の補助板「夜間点滅式」に合わせた）。CSP が無いときは、主な道が青、脇道が赤のまま。 片側が赤になってから反対側が青になるまでは 1.5 秒（`CLEAR`）。1 回りは 51 秒、矢印のあるかやくぼは 44.5 秒。

### 描画の重さ

ガードレールや葉のように長くつながる物（`OBJ_`・`LINE_`）は、書き出す直前に `parts.tiled` が 60 m 四方ごとに分ける。視界の外を描かず、距離で消す設定（`build.SEEN`）が物の近くで効くようにするため。RTX 3070、3 画面 5760×1080、AE86 1 台、上限なしで測ると、分ける前は 120 m か 450 m で 72〜81 fps に落ちる回が 7 回中 6 回あり、分けた後は 5 回とも 102 fps 以上。木を軽くする案（枝を 60 m で省く、板の絵への切り替えを 80 m にする）は効かなかった。

### 逆走の印と走行ライン

AC は、車に一番近い走行ライン（`fast_lane.ai`）の向きと車の向きを比べて、逆走の印（画面中央の赤い進入禁止）を出す。二ツ塚峠だけの線だと、秋川街道やコンビニで遠くの線と比べられ、正しく走っていても印が出る。そのため、どのレイアウトの線も秋川街道・永田橋通り・1 周の道の往復まで続けている（全長 14〜15.5 km。`track.LAYOUTS` の `tour` を `lane.tour` がつなぐ）。

- 下りと上りは、峠の区間には計測の向きの線だけを置く。道幅いっぱいに走っても印は出ないが、峠を反対向きに走ると出る
- Kayakubo（`kayakubo`、コンビニの駐車場から）は峠も往復の線にしている。秋川街道・永田橋通り・1 周の道（全レイアウト）と、このレイアウトの峠では、センターラインを越えて対向車線を走ると出る
- 下りと上りの線は、計測が終わった所（`halt` が指す区間の終わり）で速さを 0 にし、AI の車をそこで止める
- CSP の `physics.setWrongWayPenalty` は、スタートへ戻す罰を止めるだけで、印は消えなかった（0.3.2-preview67）
- 走行試験で車の速度をスクリプトから与えるときは、上向きの成分を入れない。車が浮いたまま 5 秒たつとスタートへ戻され、コースの不具合に見える

### 周回レースの走行ライン

`full_lap` の線は `lap.py` が作る。`track.LAYOUTS` の `lap` に書いた区間（二ツ塚峠 `home`、1 周の道 `loop`、かやくぼ交差点の `yard`、秋川街道 `far`）の道の中心と幅をつなぎ、道の端から `HALF + MARGIN`（1.40 m）内側の範囲で、曲がりの変化が最も小さくなる線を解く（ADMM、約 1 秒）。始まりと終わりがつながった輪で、`ai/fast_lane.ai` の左右の余白には舗装の端までの距離を入れる。

`full_lap_reverse` は同じ道の逆回りで、`lap` の区間の順と向きを逆に書く。スタートの線は同じ秋川街道の直線（`a` 2,790 m）に置く。コース選択の図（`outline.png`）には、周回の向きを三角で描く。

この 2 つだけ `run` が `circuit` で、計測の線は `AC_TIME_0`（秋川街道）、`AC_TIME_1`・`AC_TIME_2`（二ツ塚峠に入る所と出る所）。

### リプレイカメラ

`cameras.py`（和田峠から写した）が、各レイアウトの `data/cameras.ini`（TV 1）と `cameras_1.ini`（TV 2）を書く。道の脇の、舗装の外で物に埋まらず、車の通り道の 9 割以上が見える所を選ぶ。木の葉・低い木・遠景の木の板は、道から 35 m までのものを見通しの邪魔に数える。電線・網・草は数えない。

カメラは走行ラインに沿って、秋川街道とコンビニの駐車場にも置く。隠れる所では、道の上の高い位置も候補にする（`cameras.ABOVE`）。それでも 9 割に届かない所が、林の中に TV 1 で 8〜9 か所、TV 2 で 11 か所ある。レンズの前 9 m に植え込み・柱・金網がかかる場所は、画面をふさぐ割合だけ減点する（`cameras.crowded`）。

### 景色

- `canopy.py`：点群の一番上の面から木のてっぺんの位置と高さを拾う。航空写真の緑の濃さで針葉樹と広葉樹に分ける
- `land.outer`：測量の外の山。`build.CLOSE` から 3.4 km までの林には、木立の絵の板（`stands`、46×11.5 m）を並べる。林とみなすのは、傾いている所と、周り 500 m の谷より 20 m 以上高い所。測量のある地面の上には立てない
- `forest.py`：その位置に木を立てる。道から 34 m までは枝葉のある木、離れると 2 枚の板の絵に替わる。点群の無い所は、航空写真で森と判定した所に植える。舗装・建物・擁壁の中には植えず、道の上 4.6 m より低い枝は落とす。崖にはつるを這わせる 道から 11 m までの、木の下になる斜面には背の低い下草（`undergrowth`）を生やす。急な斜面のつるの葉（`vines`）は 1 枚ずつ傾ける。
- `forest.propped` は下に葉の無い低木の葉を外し、`forest.parted` は電柱・標識・ミラーの柱のそばの低木を、地面から 0.9 m までにする
- 地面は `mesh.cut` で交差点と敷地の輪郭にぴったり沿って割り、三角の土が舗装の中へ出ないようにする。舗装の幅が急に変わる所は `build.tapers` が 3 m かけてすりつける
- 秋川街道では、点群の高い点に電線・電柱・屋根が混ざって木になる。`forest.crowned` が航空写真で樹冠の色かどうかを確かめ、明るい灰色（舗装・屋根）の上の木は立てない（`make.py` の `seen=True`）。峠の木はこれまでどおり
- 路面の材質（`lane`、`road_red` など）は `ksSpecular` を 0 にする。少しでもあると、上から見たときに白く光り、白線を描いた路面との境に色の段差が出る
- 空き地（`land.lot_parts`）は、交差点の形の縁とその 0.35 m 内側に点の列を入れてから三角に割る。格子のままだと、道との境がギザギザになる
- 法枠（`verge.frame`）の面の絵は横 4・縦 2 マス分で、1 マスの下の端が枠に合う（`looks.cribs`）。枠は `rib_concrete`。門柱（`structures.formed`）の絵は上端から 3.2 m 分で、雨だれが上から垂れる（`looks.formwork`）
- 1 周の道の店（`structures.csv` の `premises`、`premises.py`）は、壁の輪郭を時計回りに書き、面ごとのガラス・看板・ひさし・手すりを `premises.STYLES` に寸法で持つ。店の名前と印は架空
- 生コン工場（`plant`、`plant.py`）の点は、塔 2 本、コンベヤ 2 本の上端と下端の順。高さは点群から取った
- 塀（`garden`）の様式は、`block`・`rib`（`+pickets`・`+rail` で柵付き）、`concrete`（打ち放し）、`split`（割肌の大きなブロック）、`slats`（板塀とコンクリートの土台）、`cobble`、`panels`、`boards`
- 歩道（`paved.csv`）の種類は、`kerbwalk`（コンクリート）、`kerbwalk_brick`（れんが敷き、材質 `walk_brick`）、`kerbwalk_tar`（古いアスファルト、材質 `walk_tar`）、`kerbwalk_grey`（灰色のれんが敷き、材質 `walk_grey`）、`kerbwalk_orange`（縁石がオレンジ）。脇道の口の端は高さ 0.02 m まで下げる
- 歩道の縁石の高さは、輪郭の道側の点の 3 つ目の値で決める。低くする（0.025 m）のは、東京都のオルソで出入口・横断歩道・脇道の口が見える所だけにする。点群の段差だけで決めると、植え込みや影のある所まで低くなる。低い所には植え込み（`roadside.csv` の `hedge`）・後ろの柵・街路樹を置かない。`tests/test_kerbs.py` が確かめる。周回路の `roadside.csv` の `start`・`end` は道の `s` で、`lanes.csv` の中心線を先頭から測った長さより約 9.8 m 小さい
- 秋川街道の道の幅には歩道の一部まで入っている所があり、標高をそのまま使うと、縁石の手前の路面が歩道の高さへ盛り上がる。`pavement.lowered` が、歩道の手前 1.4 m から内側を車道の高さに下げる（橋の上は除く）。周回の AI の線（`lap.py`）は、歩道の縁石も壁と同じように避ける
- 歩道の途切れる端は、`pavement` が角を丸め、縁石を端から奥まで回す。奥の高さは縁石にそろえて下げる（`pavement.eased`・`loose`）。続く歩道と触れている端は丸めない
- 敷地や脇道の舗装が重なる所は、`land.bared` が後の行の下に隠れる面を消す。舗装のあいだに残った土の三角は、航空写真で舗装と分かる所だけを `paved.csv` の `corner_…` で埋める。生け垣・畑・斜面は埋めない
- 小さな物：`booth`（電話ボックス）、`vending`（自動販売機）、`stock`（資材の山。点は両端、`base` は幅、様式は `pipes`・`forms`）、看板の様式 `school_way`。1 周の道の並木は `data/circuit/trees.csv`
- 塀と柵の線（`structures.settled`）：点を結んだ線は、角を残して 3 m の幅でならす。足元の高さは、前後 4 m の地面から求めた傾きにそろえる（地面が 0.3 m 以上埋めるときは幅を狭める）。ブロック塀とパネルの段は 0.2 m（ブロック 1 段）ごとで、地面が次の段まで上がった所にだけ付く（`forecourt.stepped`）。ほかの塀は段を付けず、傾きに沿わせる。金網（`net`）は平面の線をならさない。脇道と車の出入口では、行を分けて口を空ける
- 壁から地面が出ないようにする処理：石垣（`masonry`）は、地面の処理が全部終わった後に `structures.backed` で壁の内側と天端の裏 0.35 m までを足元より低くする。歩道まで 1.5 m 以内の塀は、`plots.fronted` で前の土を歩道の高さまで下げ、下げた分だけ塀を下へ伸ばす
- 脇道の通行止めは、奥ではなく交差点・本線側の口のすぐ内側に、本線と平行に置く（本線・歩道・横断歩道・停止線にはかけない）。人だけが通る階段の前には置かない。看板の先に見える道も `paved.csv` の `ahead_…` で作っておく（測量のある範囲まで）。交差点と脇道の口のふちは `junction.rimmed` が 1 m の幅で内側の高さにそろえ、土手を拾ってとがるのを防ぐ。敷地が歩道や交差点と接する所は `junction.seamed` が歩道の高さへ 4 m かけてすり付け、歩道沿いのれんが敷きは `junction.followed` が歩道の高さにそろえる。橋の下の地面との段差は `build.hem` が土の幕でふさぐ
- 生垣と茂み（`hedge`・`thicket`・`ivy`）は、交差点と脇道の舗装にかかる部分を `roadside.trimmed` で切る。行を分けて書かなくてよい
- `namestone`（施設名の石。向きは `facing`）、`workshop`（間口の開いた整備工場。点は前の 2 点、`base` は奥行き）
- `oldpump`：屋根の無い所に残った、使われていない給油機。塀の様式 `stucco` は白い塗り壁。`concrete`・`split`・`slats` に `+pickets` を付けると、上に白い柵が載る
- `masonry`：土手の前に立てる石積みの擁壁。点は壁の足元、`base` は土手の上の端を探す奥行き（m）。高さと傾きは標高から求め、面から出る土は `structures.terraced` が地形のほうを削る。点に 3 つ目の値を書くと、それが壁の高さ（m）になり、ほぼ垂直に立って後ろを土で埋める（土手のほうが壁より高い所に使う）。様式は `dark`（黒ずんだ谷積み）・`stone`（苔のある谷積み）・`cobble`（丸い川石）・`salmon`（塗り壁）に、`+cap`（コンクリートの笠）・`+pickets`（上の黒い柵）・`+ivy`（上から垂れるツタ）を足す
- 敷地（`yard_…`）の輪郭は、擁壁や土手の急な斜面にかけない（`tests/test_circuit.py` で調べる）
- `data/circuit/lids.csv`：ふたのある水路。輪郭（`東:北:高さ`）の中の標高を、その高さの面に置き換えてから舗装を敷く
- ガードレール（`roadside.csv` の `rail`）は様式 `white` で白い塗装になる
- CSP の雨の設定（`fx.py`）は、材質の全部が SOAKED・SMOOTH・ROUGH・LINES のちょうど 1 つに入る（電線を除く）。`tests/test_fx.py` が書き出したコースで確かめる
- `tools/check_paint.py` は、側溝・ふた・縁石に重なる標示を数える。縁石そのものに塗られた黄色（`road_lemon`）は数えない
- `land.py`：道から 45 m より先の地面に航空写真を貼る。測量の範囲の外は、国土地理院の標高で 4 km 先まで山を作る

## 確かめる

```powershell
uv run python tools/check_road.py
```

AI に走らせて記録する。`AC_GAME` と `AC_DOCS`（ドキュメントの Assetto Corsa フォルダ）が要る。

```powershell
uv run python tools/ai_run.py ko_futatsuzuka_pass downhill ks_toyota_ae86,ks_mazda_miata 4 130 log.csv 1
```

車はコンマで区切って並べると、順番に割り当てる。

```powershell
uv run python tools/ai_check.py downhill log.csv
```

まとめて走らせるとき：

```powershell
uv run python tools/check_all.py
```

当たり判定、道と歩道のつながり、3 地区の物の検査、全部のテストを、空きメモリを見ながら同時に走らせる。結果は `build/checks/` に 1 つずつ残る。

```powershell
uv run python tools/check_objects.py
```

書き出したコースの見える物を全部調べる（1 分ほど）。地面とつながらず浮いた物、地面の下の物、根元が浮いた物、壁の下の隙間、看板の埋まり・隠れ、枝葉の浮き、木の幹が刺さった物、電柱と重なる物、路面に隠れる・浮く線、脇道と地面の段、建物の中の木。

- 縁の段と、敷地の上に出た地面は、上から見える面だけで数える。縁の段は縁から 5 cm 横で測る
- 生け垣と石垣は中が空洞なので、外に見える縁の下だけを調べる（`gaping`）
- 低木は、下に葉の無い葉の札が浮いていないかを調べる

```powershell
uv run python tools/check_fit.py
```

道と歩道のつながりを全線で調べる（15 秒ほど）。車道と歩道の上に出た建物、脇道と本線の舗装のつなぎ目（段差 3 cm 超、間に見える地面）、歩道の途中の段差と切れ目、隣り合う歩道の端のずれ。前の 2 つが 1 か所でもあれば不合格にする。

- 脇道の口は `junctions.json` の輪郭で書く。本線の側は、道の端より 1 m 内側まで入れる
- 歩道が脇道で切れる所は、端を 2 cm まで下げる（`paved.csv` の 3 つめの数）

```powershell
uv run python tools/check_colliders.py
```

当たり判定を調べる。同じ位置に重なった当たりの面、路面の穴、道や交差点から 5 度ごとに水平に見て外周の壁が切れていないか、舗装の上に出た透明な壁（0.6 m 以内に見える物が無い所）、1 つの形で 65,535 面を超えた当たり（超えた分はゲームで効かない）、道から 3 m 以内で胸の高さに当たり判定の無い物（0.5 m より離れている物）。

当たりの形は `parts.shared` が場所ごとに 3 万面以下へ分ける。歩道の外側の地面は `pavement.bermed` が歩道の縁の高さまで盛り、舗装の下に隠れる地面は `cover.cleared` が消すか沈める。敷地と歩道の間に残る、先が細くなる草の隙間（80 cm 未満）は `cover.joined` が舗装で埋める。

見えない壁は `hardware.slab` で作る。厚み 12 cm で、面はすべて外側を向く。同じ位置に表と裏を重ねた板にしない。

`1WALL_…` の `WALL` は `surfaces.ini` に登録しない。AC の標準の一覧にも公式コースにも無く、登録したコース（和田峠）では車が壁に横から当たると上へ押されて乗り越えた。登録の無い公式の Magione では、同じ当て方で 60 回とも止まった。

```powershell
uv run python tools/vao.py build/ko_futatsuzuka_pass
```

VAO を作り直す（`make.py track` が毎回行う。15 秒ほど）。`--check` で形と合っているかだけを見る。

`tools/ac_run.py` の `--sun`（太陽の角度。-16 で正午、118 で夜）と `--weather`（15 晴れ、7 雨）で、決めた地点を撮る。霧は粒子がたまるまで 10 秒ほどかかる。

```powershell
uv run pytest -q
```

```powershell
uv run ruff check .
```

AI の線の左右の余白（`fast_lane.ai` の `side_left`・`side_right`）は、車が線から左右に離れてよい幅として使われる。2 m より小さいと、足りない分だけ反対側へ逃げて走る（AE86 で測った値：左右 0.1 m なら 2.3 m 左、3 m なら 0.15 m）。下りも上りも左右とも 2.5 m にしている（`lane.ROOM`）。線は左側車線の、白線の外の舗装の端とセンターラインの間を 45：55 に分ける所を通る（`lane.INNER`）。カーブの内側に寄りすぎないよう、センターラインから 1.7 m（狭い所は車線の真ん中）より近づけない（`lane.CLEAR`）。`ai_check.py` は、計測の終わりまでに車体がセンターラインをまたいだ時間も出す。

`ai_check.py` は上下の揺れの大きい所も 8 か所まで出す。

## 配布用の zip

```powershell
uv run python tools/pack.py
```

`dist/` に 2 つの zip を作る（30 秒ほど）。先に `make.py track` で作っておく。

- `ko_futatsuzuka_pass-<版番号>.zip`：`build/` のコース（約 1.4 GB）
- `futatsuzuka_distance-<版番号>.zip`：距離表示アプリと、今の `cache/road.pkl` の中心線（約 20 KB）

- 足りないファイル、コースのものでないファイル、`pyproject.toml` と違う版番号があると、zip を作らずに止まる。入れるファイルの一覧は `pack.needed`
- zip の根に README と LICENSE を入れる。README の画像と文書へのリンクは、GitHub の `main` を指すように書き換える（`pack.readme`）。`main` にマージするまでは開けない

## 紹介用の図と画像

```powershell
uv run --with matplotlib python tools/figures.py
```

```powershell
uv run python tools/overview.py
```

上は README の「データと精度」の図、下はコース全体図（`course-map.jpg`）を `docs/images/` に作り直す。ゲームの画面写真は `tools/ac_run.py` で撮って同じフォルダに置く。README のコース写真は `course-*.jpg`（1600×900）、投稿文の写真はそれ以外の名前のもの。コース選択画面の絵は `data/preview_<レイアウト>.png` で、書き出すときに 355×200 に縮めて入れる。版番号は `pyproject.toml` だけに書く。

```powershell
uv run python tools/cards.py docs/images/esses.jpg docs/images/course-stone-wall.jpg
```

投稿サイトのアイコン（512×512）と GitHub のソーシャルプレビュー（1280×640）を、1 つめと 2 つめの写真から作る。ソーシャルプレビューの文字の位置・書体・暗さは和田峠に合わせてある。書体は Windows に入れた Noto Sans JP を使う。

`docs/overtake.md` は投稿サイトに貼る文章。出典を変えたら `README.md`・`README.ja.md`・`docs/overtake.md`・`track.CREDITS` を一緒に直す（`tests/test_readme.py` と `tests/test_track.py` が確かめる）。

葉の絵は ambientCG の `LeafSet014`・`LeafSet022`・`LeafSet024`、草の絵は Poly Haven の `grass_medium_01` から作った（どちらも CC0）。東京都のデータの使用許諾は、G空間情報センターの[公開ページ](https://www.geospatial.jp/ckan/dataset/tokyopc-tama-2023)に CC BY 4.0 とある（2026-12-23 に確認。航空写真も同じデータセット）。

## 和田峠から写した部分

`grid`・`fill`・`points`・`road`・`mesh`・`kn5`・`texture`・`aispline`・`ailine`・`track`・`paint`・`metalpaint`・`hardware`・`parts`・`looks` の一部とそのテストは、[ac-wada-touge](https://github.com/kotaooka/ac-wada-touge) のコミット `f5f3776` から写した。

## リリース

コースの書き出しには手元の元データが要るため、CI ではビルドしない。手元で zip を作り、リリース前の確認の後に `gh release create` で付ける。

## 依存の脆弱性の検査

GitHub の `security` の検査（OSV-Scanner）が `uv.lock` を調べる。修正版が無く、使っていない機能の脆弱性だけを、期限と理由を付けて `osv-scanner.toml` で除外する。期限が来ると再び不合格になる。修正版が出たら依存を上げ、除外を消す。
