# Futatsuzuka Pass for Assetto Corsa

[English](README.md) | 日本語

**東京都が公開している点群データから作った、日の出町の二ツ塚峠と、そのまわりの道の Assetto Corsa 用コースです。**

道の形、勾配、道幅、まわりの地形は、東京都の 0.25 m 標高データから起こしました。1.4 km の峠に、秋川街道と永田橋通りをつないであり、1 周 7.6 km を走れます。コンビニやガソリンスタンド、道沿いの駐車場にも入れます。

実際の場所：[Google マップで見る](https://www.google.com/maps?q=35.7576,139.2535)

![石積みの擁壁の下のカーブ](docs/images/course-stone-wall.jpg)

- コース名：Futatsuzuka Pass（フォルダ名 `ko_futatsuzuka_pass`）
- 道：二ツ塚峠 約 1.4 km（標高差 54 m、道幅はほとんどの区間で 7.6〜10.2 m）、秋川街道 約 3.1 km、永田橋通りから峠へ上がる道 約 3.3 km
- 季節は夏

| レイアウト | 走り方 | 計測 | 台数 |
|---|---|---|---|
| Downhill | T 字路から Y 字路へ、左側車線を下る | 1.26 km | 4 |
| Uphill | Y 字路から T 字路へ、左側車線を上る | 1.26 km | 4 |
| Kayakubo | かやくぼ交差点のコンビニの駐車場から出て、自由に走る。オンラインの集まり向け | 峠の下りだけ | 18 |
| Full Lap | 秋川街道 → 二ツ塚峠の下り → 永田橋通りを、道幅いっぱいに使って周回する | 1 周 7.6 km | 12 |
| Full Lap Reverse | Full Lap の逆回り。永田橋通り → 二ツ塚峠の上り → 秋川街道 | 1 周 7.6 km | 12 |

どのレイアウトでも、全部の道を走れます。

## コース図

矢印は Full Lap の進む向き、下の図はその高低です。Full Lap Reverse は逆に回ります。

![コースの全体図](docs/images/course-map.jpg)

## 入れ方

1. [リリースのページ](https://github.com/kotaooka/ac-futatsuzuka-touge/releases)から `ko_futatsuzuka_pass-（版番号）.zip` をダウンロードする
2. Content Manager に zip をドラッグし、「Install」を押す
   - 手で入れるときは、zip の中の `content` フォルダを Assetto Corsa のフォルダに上書きする
3. コースの一覧で「Futatsuzuka Pass」を選ぶ

[OVERTAKE](https://www.overtake.gg/downloads/futatsuzuka-pass-tokyo.90187/) でも公開しています。

`content/tracks/ko_futatsuzuka_pass` がすでにある場合は置き換わります。

## 必要なもの

- Assetto Corsa 1.16.4
- Custom Shaders Patch
- Sol か Pure

## 画面写真

<table>
<tr>
<td width="50%"><img src="docs/images/course-t-junction.jpg" alt="頂上側の T 字路" width="100%"><br>頂上側の T 字路</td>
<td width="50%"><img src="docs/images/course-hedges.jpg" alt="生け垣の間のカーブ" width="100%"><br>生け垣の間のカーブ</td>
</tr>
<tr>
<td width="50%"><img src="docs/images/course-chevrons.jpg" alt="カーブの赤い舗装とくの字の線" width="100%"><br>赤い舗装とくの字の線</td>
<td width="50%"><img src="docs/images/course-rain-night.jpg" alt="雨の夜ののり枠の斜面" width="100%"><br>雨の夜、のり枠の斜面の前</td>
</tr>
<tr>
<td colspan="2"><img src="docs/images/course-y-junction.jpg" alt="ふもと側の Y 字路" width="100%"><br>ふもと側の Y 字路</td>
</tr>
<tr>
<td width="50%"><img src="docs/images/course-kayakubo.jpg" alt="かやくぼ交差点" width="100%"><br>かやくぼ交差点</td>
<td width="50%"><img src="docs/images/course-sakamoto.jpg" alt="秋川街道の坂本交差点" width="100%"><br>秋川街道の坂本交差点</td>
</tr>
<tr>
<td width="50%"><img src="docs/images/course-akigawa-bend.jpg" alt="秋川街道、林の中のカーブ" width="100%"><br>秋川街道、林の中のカーブ</td>
<td width="50%"><img src="docs/images/course-bridge.jpg" alt="永田橋通りの橋" width="100%"><br>永田橋通りの橋</td>
</tr>
<tr>
<td width="50%"><img src="docs/images/course-drugstore.jpg" alt="永田橋通りの薬局" width="100%"><br>永田橋通りの薬局</td>
<td width="50%"><img src="docs/images/course-fuel-night.jpg" alt="夜のガソリンスタンド" width="100%"><br>夜のガソリンスタンド</td>
</tr>
<tr>
<td colspan="2"><img src="docs/images/course-bunkanomori.jpg" alt="永田橋通りの文化の森入口交差点" width="100%"><br>永田橋通りの文化の森入口交差点</td>
</tr>
<tr>
<td width="50%"><img src="docs/images/course-loop-bend.jpg" alt="ふもとから峠へ上がるカーブ" width="100%"><br>ふもとから峠へ上がるカーブ</td>
<td width="50%"><img src="docs/images/course-loop-forest.jpg" alt="杉林の中のカーブ" width="100%"><br>杉林の中のカーブ</td>
</tr>
</table>

## データと精度

| データ | 使い方 |
|---|---|
| 東京都デジタルツイン実現プロジェクト 多摩地域点群データ（標高、航空写真、点群。2022 年 7 月〜2023 年 1 月計測） | 路面の高さ、道の端、地形、木と建物の位置と高さ、道から離れた地面の色 |
| OpenStreetMap | 道を探し始める線 |
| 国土地理院 標高タイル | 遠くの山。1 m メッシュは路面の高さの照合にも使用 |

道の端は、標高データ、航空写真、レーザーの反射の強さから求めました。水色の線が道の端、橙の点線が OpenStreetMap の線です。

![標高データの陰影図に、道の端と OpenStreetMap の線を重ねた図](docs/images/elevation-and-road.jpg)

道幅は広げていません。下の図は、標高データの断面にコースの路面を重ねたものです。

![320 m、840 m、1250 m 地点の断面](docs/images/cross-sections.png)

下の図と表は、二ツ塚峠の区間のものです。まず、T 字路から Y 字路までの高さと勾配です。下の段は、別の測量である国土地理院の標高（1 m メッシュ）との差です。

![標高、20 m ごとの勾配、国土地理院の標高との差](docs/images/elevation-profile.png)

同じ東京都のデータに入っている航空写真に、コースの道の端を重ねた図です。数字は T 字路からの距離（m）です。

![航空写真に、コースの道の端と距離を重ねた図](docs/images/aerial-and-road.jpg)

レーザーの点群を上から見た図です。色は地面からの高さです。

![点群を上から見た図に、コースの道の端を重ねた図](docs/images/point-cloud.jpg)

| 項目 | 値 |
|---|---|
| 道の長さ | 1,366 m |
| 標高 | 304 m → 250 m（差 54 m） |
| 勾配（20 m ごと） | 平均 3.9 %、最大 6.5 % |
| 道幅 | 中央値 8.7 m、最も狭い所 7.2 m |
| 路面と東京都の 0.25 m 標高の差 | 95 % の点で 0.03 m 以内 |
| 路面と国土地理院の 1 m 標高の差 | 中央値 −0.01 m、95 % の点で 0.07 m 以内 |

道ばたの物は、種類・位置・根拠を [`data/roadside.csv`](data/roadside.csv) と [`data/structures.csv`](data/structures.csv) に 1 件ごとに記録しています。秋川街道の分は `data/akigawa/`、永田橋通りの分は `data/circuit/` にあります。合わせて 3,087 件のうち、位置を確認した物が 651 件、推定した物が 2,436 件です。数字は `tools/check_road.py`、図は `tools/figures.py` で出せます。

## 入っているもの

- 路面：黄色と白の線、赤い舗装、くの字の線、矢印、マンホールと継ぎ目（小さな段差と振動があります）
- 当たり判定：ガードレール、金網、擁壁、法面、建物、電柱など
- 店：コンビニ（店内と駐車枠つき）、ガソリンスタンド、薬局、直売所など。店や施設の名前と看板は架空のものです
- 景色：点群から位置を決めた杉と広葉樹の森、植え込み、石積み、のり枠、ガードレール、カーブミラー、標識、信号機、電線、沿道の建物
- AI：すべてのレイアウトの走行ラインとアイデアルライン。AI の車と走れるのは Downhill、Uphill、Full Lap、Full Lap Reverse。Kayakubo では、AI の車は駐車枠から出られない
- リプレイカメラ：2 組
- CSP：街灯、窓明かり、青・黄・赤と切り替わる信号、雨の水たまり、草、霧、VAO

### 距離表示アプリ（Futatsuzuka Distance）

コースの開発用に作ったアプリです。T 字路からの距離（m）と、道の中心からの左右のずれを表示します。気になる場所を「680 m の左」のように伝えるときに使います。左右は、下り方向に見た側です。

コースとは別の zip（`futatsuzuka_distance-（版番号）.zip`）で配っています。入れなくてもコースは走れます。入れ方はコースと同じで、Content Manager の「設定 → Assetto Corsa → Apps」で `futatsuzuka_distance` を有効にします。

## 出典

| もの | 出典 | 条件 |
|---|---|---|
| 地形・道・木・建物・地面の色 | 東京都デジタルツイン実現プロジェクト 多摩地域点群データ（標高・点群・航空写真。東京都）を加工して作成。[公開ページ](https://www.geospatial.jp/ckan/dataset/tokyopc-tama-2023) | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/deed.ja) |
| 道の位置 | © [OpenStreetMap](https://www.openstreetmap.org/copyright) contributors | [ODbL 1.0](https://opendatacommons.org/licenses/odbl/1-0/) |
| 遠くの山 | 国土地理院 [地理院タイル（標高タイル）](https://maps.gsi.go.jp/development/ichiran.html)を加工して作成 | [国土地理院コンテンツ利用規約](https://www.gsi.go.jp/kikakuchousei/kikakuchousei40182.html) |
| 路面・地面・樹皮・コンクリート・壁の質感、電柱・金網・カバーをかけた車の部品、草 | [Poly Haven](https://polyhaven.com/)（質感と部品の一覧は `src/futatsuzuka/assets.py`、草は `grass_medium_01`） | CC0 |
| 葉 | [ambientCG](https://ambientcg.com/) の LeafSet014、LeafSet022、LeafSet024 | CC0 |
| 看板の文字 | Zen Maru Gothic（Copyright 2021 The Zen Maru Gothic Project Authors）、Zen Kaku Gothic New（Copyright 2022 The Zen Kaku Gothic Project Authors）、M PLUS 1p（Copyright 2016 The M+ Project Authors）、M PLUS Rounded 1c（Copyright 2016 The Rounded M+ Project Authors）、Mochiy Pop One（Copyright 2020 The Mochiypop Project Authors）、Yuji Boku（Copyright 2021 The Yuji Project Authors）、Archivo Narrow（Copyright 2019 The Archivo Narrow Project Authors） | SIL Open Font License 1.1 |

- コースを再配布・改変するときは、東京都、OpenStreetMap、国土地理院の表示を残してください
- 出典の各団体が、このコースの内容を確認・保証したものではありません

## 現実の道路では

このコースはシミュレーターの中で走るためのものです。実際の二ツ塚峠は、地元の人が使う公道です。現実の公道では交通法規を守り、安全運転を心がけてください。

## ライセンス

このリポジトリのプログラムは [MIT License](LICENSE) です。非公式のコースで、Kunos Simulazioni とは関係ありません。

開発者向け：[docs/development.md](docs/development.md)
