# Futatsuzuka Pass for Assetto Corsa

東京都日の出町の二ツ塚峠を、東京都が公開している点群データから作る Assetto Corsa のコースです。

**制作中です。まだ配布していません。**

- 区間：二ツ塚峠の T 字路から、ひので斎場前の Y 字路まで（約 1.4 km）
- レイアウト：両端で U ターンして左側車線を走る周回（約 2.7 km）、下り、上り

## 出典

- 地形・道路：東京都デジタルツイン実現プロジェクト 多摩地域点群データ（東京都、CC BY 4.0）
- 道路の位置：© OpenStreetMap contributors（ODbL 1.0）
- 遠くの山：[国土地理院 地理院タイル（標高タイル）](https://maps.gsi.go.jp/development/ichiran.html)を加工して作成
- 路面・草・岩・樹皮・コンクリートなどの質感、電柱の腕金・碍子・変圧器、金網：[Poly Haven](https://polyhaven.com/)（CC0。一覧は `src/futatsuzuka/assets.py`）
- 葉の絵のもと：[ambientCG](https://ambientcg.com/)（CC0）
- 標識の文字：Zen Maru Gothic（SIL Open Font License 1.1）

標識と看板は、現地の今の様子（Google ストリートビュー、2025 年 8 月の撮影）を見て文字を合わせ、絵柄はすべて描き起こしました。ストリートビューの画像は使っていません。施設名は少しもじった架空の名前で、電話番号や団体名は省きました。位置が目測の物もあります。

木は、点群と航空写真から読み取った木の位置と高さに合わせて立てています。種類は航空写真の色からの推定です。沿道の建物の位置・形・高さは点群と航空写真に合わせ、壁や窓の見た目は現地の様子に似せて描きました。点群の無い範囲の建物の高さは目測です。

## 現実の道路では

シミュレーター専用のコースです。実際の二ツ塚峠は生活道路です。公道では交通法規を守り、安全に運転してください。

## ライセンス

プログラムは [MIT License](LICENSE)。非公式のコースで、Kunos Simulazioni とは関係ありません。

## 開発者向け

[docs/development.md](docs/development.md)
