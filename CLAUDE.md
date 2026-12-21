# CLAUDE.md

東京都の点群データから二ツ塚峠の Assetto Corsa トラックを作る Python の道具。仕様は SPEC.md、計画は docs/plans/。

## 作業ルール
- 進め方・確かめ方・Issue・コミットの規則は app-dev-workflow スキル、コース作りの事実は ac-touge-track スキルに従う。ここにはこのリポジトリ固有のことだけを書く。
- 確かめ方：`uv run pytest -q`、`uv run ruff check .`、AC での読み込みと走行。
- README は使う人向け、開発の手順は `docs/development.md`。

## コミット
- 作者・コミッタは `kotaooka <115392256+kotaooka@users.noreply.github.com>`。

## 分かっている事実
- 距離 `s` は T 字路を 0 とし、南へ下る向きの m。左右も下り方向で見た側。
- 座標：東 = +X、上 = +Y、北 = -Z。原点は `grid.ORIGIN`。
- OSM の道は way 93275423。T 字路は節点 1081204005、Y 字路は way の途中の節点。
- 作業フォルダのパスが長いと git が止まる。`git config core.longpaths true` をこのリポジトリに設定する。
- 同じ理由で pyproj の DLL が読めないことがある。`UV_PROJECT_ENVIRONMENT` で仮想環境を短い場所に置く。
