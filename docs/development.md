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

## 確かめる

```powershell
uv run pytest -q
```

```powershell
uv run ruff check .
```

## 和田峠から写した部分

`grid`・`fill`・`points`・`road`・`mesh`・`kn5`・`texture`・`aispline` とそのテストは、[ac-wada-touge](https://github.com/kotaooka/ac-wada-touge) のコミット `f5f3776` から写した。

## リリース

コースの書き出しには手元の元データが要るため、CI ではビルドしない。手元で zip を作り、リリース前の確認の後に `gh release create` で付ける。
