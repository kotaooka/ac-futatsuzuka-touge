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
| `cache/branches` | 葉と草の絵 `leaf_a`・`leaf_b`・`leaf_c`・`grass.png`（和田峠の `tools/blender/` で作ったもの。`ac-wada-touge` の `cache/branches` から写す） |

```powershell
uv run python tools/make.py assets
```

質感の素材と書体を取得する。すでにあるファイルはダウンロードしない。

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

コースを `build/` に書き出し、環境変数 `AC_GAME` のフォルダへ入れる。路面と地面の絵は 102.4 m 四方ごとに塗って `cache/tiles` に残す。塗り方・線・道・`data/surface.csv` が変わったときだけ塗り直す（3 分ほど。塗り直しが無ければ 20 秒ほど）。`cache/tiles` は消してよい。

- `data/surface.csv`：赤い舗装（`red`）、横断する補修跡（`across`）、縦の補修跡（`trench`）。`trench` の位置は「`s:中心からの m`」で、左が正
- `data/roadside.csv`：道ばたの物。`start`・`end` は `s`、`side` は下り方向で見た側、`offsets` は舗装の縁から外への m を区間に等間隔で並べたもの。`certainty` は「確認」（点群や航空写真で位置が分かる）か「推定位置」（走行動画から。数 m ずれうる）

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

## 和田峠から写した部分

`grid`・`fill`・`points`・`road`・`mesh`・`kn5`・`texture`・`aispline`・`ailine`・`track`・`paint`・`metalpaint`・`hardware`・`parts`・`looks` の一部とそのテストは、[ac-wada-touge](https://github.com/kotaooka/ac-wada-touge) のコミット `f5f3776` から写した。

## リリース

コースの書き出しには手元の元データが要るため、CI ではビルドしない。手元で zip を作り、リリース前の確認の後に `gh release create` で付ける。
