# overtake.gg に出すときの文章と画像

投稿はユーザーが行う。欄ごとに、下の文をそのまま貼る。`<version>` は `pyproject.toml` の版番号に置き換える。

| 欄 | 入れるもの |
|---|---|
| Title | Futatsuzuka Pass (Tokyo) |
| Tag line | 1.4 km mountain pass in Hinode, Tokyo, built from public point cloud data. Loop, downhill and uphill |
| Attach files | `ko_futatsuzuka_pass-<version>.zip` |
| Version number | `<version>` |
| Tags | touge, japan, tokyo, hinode, mountain pass, hillclimb, downhill, lidar, csp, rainfx, night |
| Additional information URL | https://github.com/kotaooka/ac-futatsuzuka-touge |
| Icon | [icon.png](images/icon.png)（512×512） |

## Description

Futatsuzuka Pass is a two-lane mountain road in Hinode, on the western edge of Tokyo. This track covers the 1.4 km from the T-junction at the top to the Y-junction at the bottom.

The real place: https://www.google.com/maps?q=35.7576,139.2535

BUILT FROM DATA

The road shape, gradient and width come from the 0.25 m elevation data published by the Tokyo Metropolitan Government. The road is not widened. At 95 % of points the road surface is within 0.03 m of that data, and within 0.07 m of the separate GSI 1 m elevation.

![Road edges over the elevation data](images/elevation-and-road.jpg)

![Elevation and gradient](images/elevation-profile.png)

TRACK

- Loop: about 2.8 km a lap in the left lane, with a U-turn at each end
- Downhill and Uphill: 1.26 km timed
- 54 m of height difference, 3.9 % on average and 6.5 % at the steepest
- 7.6 to 10.2 m wide for most of its length
- Up to 4 cars, with AI on all three layouts

![Stone wall](images/stone-wall.jpg)

![Chevrons](images/chevrons.jpg)

![Bends](images/esses.jpg)

![Concrete frame](images/frame-wall.jpg)

![T-junction](images/t-junction.jpg)

FEATURES

- Trees placed from the point cloud, one by one
- Red paving, chevrons, manholes and joints that you can feel
- Two sets of replay cameras
- With Custom Shaders Patch: street lamps, lit windows, traffic lights that flash at night, puddles, grass, mist and VAO

![Night](images/night.jpg)

![Rain](images/rain.jpg)

The roads beyond both junctions are closed with roadworks barriers for the game. Names of facilities on signs are made up.

REQUIREMENTS

- Assetto Corsa 1.16.4
- Custom Shaders Patch for the lights, rain, grass and mist (made and tested with 0.3.2-preview67)
- Sol or Pure, if you want night and weather

INSTALL

Drag the zip onto Content Manager and press "Install". To install by hand, copy the `content` folder over your Assetto Corsa folder.

CREDITS AND DATA

- Terrain, road, trees, buildings and colour of the ground: made from the Tokyo Digital Twin Project point cloud, elevation and aerial photo data for the Tama area (Tokyo Metropolitan Government, CC BY 4.0). https://www.geospatial.jp/ckan/dataset/tokyopc-tama-2023
- Position of the road: © OpenStreetMap contributors (ODbL 1.0). https://www.openstreetmap.org/copyright
- Distant hills: made from GSI Tiles (elevation tiles), Geospatial Information Authority of Japan. https://maps.gsi.go.jp/development/ichiran.html
- Textures, fittings and grass: Poly Haven (CC0). https://polyhaven.com/
- Leaves: ambientCG (CC0). https://ambientcg.com/
- Lettering on signs: Zen Maru Gothic (SIL Open Font License 1.1)

These organisations have not checked or endorsed this track. This is an unofficial track and is not affiliated with Kunos Simulazioni.

PLEASE DRIVE RESPONSIBLY

This track is for sim racing only. The real Futatsuzuka Pass is a public road used by local people. On public roads, always obey traffic laws and drive safely.
