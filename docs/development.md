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
| `cache/grd25`、`cache/grd50` | 標高 0.25 m、0.5 m（12 図郭） |
| `cache/ortho` | 航空写真（12 図郭） |
| `cache/lp` | 点群 LAS（道が通る 6 図郭） |
| `cache/osm.json` | OpenStreetMap |
| `cache/cc0`、`cache/fonts` | 質感の写真素材（Poly Haven、CC0）と書体（OFL） |
| `cache/branches` | 葉と草の絵 `leaf_a`・`leaf_b`・`leaf_c`・`grass.png`（和田峠の `tools/blender/` で作ったもの。`ac-wada-touge` の `cache/branches` から写す）、針葉樹の枝 `cedar_a`・`cedar_b`、遠くの木の絵 `far_conifer`・`far_leafy` |
| `cache/gsi10` | 国土地理院の標高タイル。`track` を作るときに足りない分だけ取得する |
| `cache/top_*.npy` | 点群から作った、木の上の面の高さ |

```powershell
uv run python tools/make.py assets
```

質感の素材、電柱と金網の 3D 部品（どちらも Poly Haven、CC0）、書体を取得する。3D 部品が無いときは簡単な形の腕金で作る。すでにあるファイルはダウンロードしない。

葉と遠くの木の絵は Blender で作る。葉の絵は `blender -b -P tools/blender/branches.py -- <出力フォルダ> <葉の写真のフォルダ>`。`trees.py` か葉の絵を変えたら、遠くの木を作り直して `cache/tiles/looks_*.pkl` を消す。

```powershell
uv run python tools/far_trees.py "C:/Program Files/Blender Foundation/Blender 5.3/blender.exe"
```

## 作る

```powershell
uv run python tools/make.py road
```

センターラインと左右の白線は、東京都の航空写真と点群の反射から読み取った値（`data/lanes.csv`。追跡したセンターラインからの位置、左が正、m）をなめらかにつなぐ。舗装はその 0.4 m 外まで。センターラインの種類は `data/centreline.csv`。交差点の舗装の輪郭は `data/junctions.json`（原点からの東・北、m。Y 字路は白線の約 0.35 m 外）。

```powershell
uv run python tools/check_turns.py
```

両端の U ターンを切り返しなしの右回りで回れるかを調べ、周回の線のもとを `cache/turns.pkl` に残す。

```powershell
uv run python tools/make.py track --install
```

コースを `build/` に書き出し、環境変数 `AC_GAME` のフォルダへ入れる。路面と地面の絵は 102.4 m 四方ごとに塗って `cache/tiles` に残す。塗り方・線・道・`data/surface.csv` が変わったときだけ塗り直す（3 分ほど。塗り直しが無ければ 1〜2 分）。`cache/tiles` は消してよい。

- `data/surface.csv`：赤い舗装（`red`）、横断する補修跡（`across`）、縦の補修跡（`trench`）。`trench` の位置は「`s:中心からの m`」で、左が正
- `data/roadside.csv`：道ばたの物。`start`・`end` は `s`、`side` は下り方向で見た側、`offsets` は舗装の縁から外への m を区間に等間隔で並べたもの。`certainty` は「確認」（点群や航空写真で位置が分かる）か「推定位置」（走行動画から。数 m ずれうる）
- `data/roadside.csv` のうち `gutter`（`plain`・`lid`・`grate`）・`kerb`（`style` は高さ m）・`wall`・`frame`（`offsets` は「すその端;上の端」）・`flags`・`tallnet`・`sheet`・`banner` は `src/futatsuzuka/verge.py` が作る。側溝と縁石は見た目だけで、当たり判定は無い
- `data/marks.csv`：路面の印。`manhole` と `chevron` の `points` は「`s`:中心から左への m」、`crosswalk`・`line`・`arrow` は原点からの「東:北」
- 看板の文字は `src/futatsuzuka/signboards.py`。施設名は実名を使わず、`HALL`・`CEMETERY` などに決めたもじりの名前だけを書く。電話番号と実在の団体名は入れない
- 根拠に「ストリートビュー（見るだけ）」とある物は、見て有無と文字を確かめただけで、位置は目測。画像は保存しない
- `data/structures.csv`：交差点の信号・建物・門・高いフェンスなど、道からの距離で書けない物。`points` は原点からの「東:北」（m）で、建物は「東:北:屋根の標高」。`base` は建物の床の標高、`high` は地面からの高さ（`hip` だけは棟の標高）、`facing` は向く方角（北 0、東 90）。`rail` は点を並べた向きの左側が表

  - `notice`（看板。`high` は板の下端の高さ、大きさは `structures.NOTICES`）、`monument`（石の銘板）、`column`（石の門柱）
  - 点群の無い所の建物は高さを目測で書く。ほかに `graves`（墓石の列）、`solar`（太陽光パネル）、`retaining`（石積み。背後の地面より高くは積まない）
- `data/paved.csv`：コースの先に続く道（`road`、点は「東:北:幅」）と駐車場など（`lot`、輪郭の「東:北」）

### 景色

- `canopy.py`：点群の一番上の面から木のてっぺんの位置と高さを拾う。航空写真の緑の濃さで針葉樹と広葉樹に分ける
- `forest.py`：その位置に木を立てる。道から 34 m までは枝葉のある木、離れると 2 枚の板の絵に替わる。点群の無い所は、航空写真で森と判定した所に植える。舗装・建物・擁壁の中には植えず、道の上 4.6 m より低い枝は落とす。崖にはつるを這わせる
- `land.py`：道から 45 m より先の地面に航空写真を貼る。測量の範囲の外は、国土地理院の標高で 4 km 先まで山を作る

## 確かめる

```powershell
uv run python tools/check_road.py
```

```powershell
uv run python tools/check_loop.py
```

AI に走らせて記録する。`AC_GAME` と `AC_DOCS`（ドキュメントの Assetto Corsa フォルダ）が要る。

```powershell
uv run python tools/ai_run.py ko_futatsuzuka_pass loop ks_toyota_ae86 1 290 log.csv 3
```

```powershell
uv run python tools/ai_check.py loop log.csv
```

```powershell
uv run pytest -q
```

```powershell
uv run ruff check .
```

AI の線の左右の余白（`fast_lane.ai` の `side_left`・`side_right`）は、車が線から左右に離れてよい幅として使われる。2 m より小さいと、足りない分だけ反対側へ逃げて走る（AE86 で測った値：左右 0.1 m なら 2.3 m 左、3 m なら 0.15 m）。周回では左右とも 2.5 m にしている。

## 和田峠から写した部分

`grid`・`fill`・`points`・`road`・`mesh`・`kn5`・`texture`・`aispline`・`ailine`・`track`・`paint`・`metalpaint`・`hardware`・`parts`・`looks` の一部とそのテストは、[ac-wada-touge](https://github.com/kotaooka/ac-wada-touge) のコミット `f5f3776` から写した。

## リリース

コースの書き出しには手元の元データが要るため、CI ではビルドしない。手元で zip を作り、リリース前の確認の後に `gh release create` で付ける。
