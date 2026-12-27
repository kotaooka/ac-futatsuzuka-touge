# Futatsuzuka Pass for Assetto Corsa

English | [日本語](README.ja.md)

**Futatsuzuka Pass in Hinode, Tokyo, and the roads around it, as an Assetto Corsa track built from Tokyo's public point cloud data.**

The road shape, gradient, width and the terrain around it come from the 0.25 m elevation data published by the Tokyo Metropolitan Government. The 1.4 km pass is joined to the main road (Akigawa-kaido) and to Nagatabashi-dori, so you can drive a 7.6 km loop. You can pull into the convenience store, the fuel stations and the car parks along the way.

The real place: [see it on Google Maps](https://www.google.com/maps?q=35.7576,139.2535)

![A bend below a stone retaining wall](docs/images/course-stone-wall.jpg)

- Track name: Futatsuzuka Pass (folder `ko_futatsuzuka_pass`)
- Roads: the pass, about 1.4 km (falling 54 m, 7.6 to 10.2 m wide for most of its length); the main road, about 3.1 km; Nagatabashi-dori and the climb back to the pass, about 3.3 km
- Summer scenery

| Layout | How it runs | Timed | Cars |
|---|---|---|---|
| Downhill | From the T-junction to the Y-junction in the left lane | 1.26 km | 4 |
| Uphill | From the Y-junction to the T-junction in the left lane | 1.26 km | 4 |
| Kayakubo | Free roam from the convenience store car park by the Kayakubo junction, made for online meets | The downhill of the pass only | 18 |
| Full Lap | Laps of the main road, the pass downhill and Nagatabashi-dori, using the whole width of the road | 7.6 km a lap | 12 |
| Full Lap Reverse | The Full Lap the other way round: Nagatabashi-dori, the pass uphill and the main road | 7.6 km a lap | 12 |

Every road can be driven in every layout.

## Course map

The arrows show the direction of Full Lap, and the graph shows its elevation. Full Lap Reverse goes the other way.

![Map of the whole course](docs/images/course-map.jpg)

## Install

1. Download `ko_futatsuzuka_pass-<version>.zip` from the [releases page](https://github.com/kotaooka/ac-futatsuzuka-touge/releases)
2. Drag the zip onto Content Manager and press "Install"
   - To install by hand, copy the `content` folder in the zip over your Assetto Corsa folder
3. Choose "Futatsuzuka Pass" in the track list

The track is also on [OVERTAKE](https://www.overtake.gg/downloads/futatsuzuka-pass-tokyo.90187/).

If `content/tracks/ko_futatsuzuka_pass` already exists, it is replaced.

## What you need

- Assetto Corsa 1.16.4
- Custom Shaders Patch
- Sol or Pure

## Pictures

<table>
<tr>
<td width="50%"><img src="docs/images/course-t-junction.jpg" alt="The T-junction at the top" width="100%"><br>The T-junction at the top</td>
<td width="50%"><img src="docs/images/course-hedges.jpg" alt="A bend between hedges" width="100%"><br>A bend between hedges</td>
</tr>
<tr>
<td width="50%"><img src="docs/images/course-chevrons.jpg" alt="Red paving and chevron markings in a bend" width="100%"><br>Red paving and chevron markings</td>
<td width="50%"><img src="docs/images/course-rain-night.jpg" alt="The concrete frame slope on a rainy night" width="100%"><br>Rain at night, by the concrete frame slope</td>
</tr>
<tr>
<td colspan="2"><img src="docs/images/course-y-junction.jpg" alt="The Y-junction at the bottom" width="100%"><br>The Y-junction at the bottom</td>
</tr>
<tr>
<td width="50%"><img src="docs/images/course-kayakubo.jpg" alt="Kayakubo junction" width="100%"><br>Kayakubo junction</td>
<td width="50%"><img src="docs/images/course-sakamoto.jpg" alt="Sakamoto junction on the main road" width="100%"><br>Sakamoto junction on the main road</td>
</tr>
<tr>
<td width="50%"><img src="docs/images/course-store.jpg" alt="The convenience store at Kayakubo" width="100%"><br>The convenience store at Kayakubo</td>
<td width="50%"><img src="docs/images/course-store-night.jpg" alt="The convenience store at night" width="100%"><br>The convenience store at night</td>
</tr>
<tr>
<td width="50%"><img src="docs/images/course-akigawa-bend.jpg" alt="A bend in the woods on the main road" width="100%"><br>A bend in the woods on the main road</td>
<td width="50%"><img src="docs/images/course-drugstore.jpg" alt="The drugstore on Nagatabashi-dori" width="100%"><br>The drugstore on Nagatabashi-dori</td>
</tr>
<tr>
<td width="50%"><img src="docs/images/course-bridge.jpg" alt="The bridge on Nagatabashi-dori" width="100%"><br>The bridge on Nagatabashi-dori</td>
<td width="50%"><img src="docs/images/course-bridge-night.jpg" alt="The bridge at night" width="100%"><br>The bridge at night</td>
</tr>
<tr>
<td colspan="2"><img src="docs/images/course-bunkanomori.jpg" alt="Bunkanomori junction on Nagatabashi-dori" width="100%"><br>Bunkanomori junction on Nagatabashi-dori</td>
</tr>
</table>

## Data and accuracy

| Data | Used for |
|---|---|
| Tokyo Digital Twin Project point cloud data for the Tama area (elevation, aerial photos and point cloud, surveyed July 2022 to January 2023) | Road heights, road edges, terrain, positions and heights of trees and buildings, colour of the ground away from the road |
| OpenStreetMap | The line used to start looking for the road |
| GSI elevation tiles (Geospatial Information Authority of Japan) | Distant hills. The 1 m mesh is also used to check the road heights |

The road edges come from the elevation data, the aerial photos and the strength of the laser reflection. The light blue lines are the road edges and the orange dashed line is OpenStreetMap.

![Hillshade of the elevation data with the road edges and the OpenStreetMap line](docs/images/elevation-and-road.jpg)

The road is not widened. This figure lays the road surface of the track over cross-sections of the elevation data.

![Cross-sections at 320 m, 840 m and 1250 m](docs/images/cross-sections.png)

The figures and table below cover the pass. First, the height and gradient from the T-junction to the Y-junction. The bottom panel is the difference from a separate survey, the GSI 1 m elevation.

![Elevation, gradient over 20 m and the difference from the GSI elevation](docs/images/elevation-profile.png)

The road edges of the track over the aerial photo from the same data. The numbers are metres from the T-junction.

![Aerial photo with the road edges and distances](docs/images/aerial-and-road.jpg)

The laser points seen from above, coloured by height above the ground.

![Laser points seen from above with the road edges](docs/images/point-cloud.jpg)

| Item | Value |
|---|---|
| Road length | 1,366 m |
| Height | 304 m to 250 m (a fall of 54 m) |
| Gradient (over 20 m) | 3.9 % on average, 6.5 % at the steepest |
| Width | 8.7 m at the median, 7.2 m at the narrowest |
| Road surface against Tokyo's 0.25 m grid | Within 0.03 m at 95 % of points |
| Road surface against the GSI 1 m elevation | −0.01 m at the median, within 0.07 m at 95 % of points |

Every object beside the road is listed with its kind, position and evidence in [`data/roadside.csv`](data/roadside.csv) and [`data/structures.csv`](data/structures.csv). The rows for the main road are in `data/akigawa/` and those for Nagatabashi-dori in `data/circuit/`. Of the 3,087 rows, 651 have a confirmed position and 2,436 are placed by estimate. The numbers come from `tools/check_road.py` and the figures from `tools/figures.py`.

## What is in the track

- Road: yellow and white lines, red paving, chevrons, arrows, manholes and joints that you can feel
- Collisions: guardrails, fences, walls, slopes, buildings and poles
- Scenery: a cedar and broadleaf forest placed from the point cloud, hedges, stone walls, concrete frames, guardrails, mirrors, signs, traffic lights, power lines and the buildings along the road
- Shops: a convenience store with its inside and marked bays, fuel stations, a pharmacy, a farm shop and more. The names and signs of the shops and other places are made up
- AI: a driving line and an ideal line for every layout. AI cars can race on Downhill, Uphill, Full Lap and Full Lap Reverse; they cannot drive out of the bays in Kayakubo
- Replay cameras: two sets
- With CSP: street lamps, lit windows, traffic lights that change, puddles in the rain, grass, mist and VAO

### Futatsuzuka Distance app

An app made for developing the track. It shows the distance from the T-junction in metres and how far you are from the centre of the road, so that a place can be described as "the left side at 680 m". Left and right are as seen going downhill.

It comes as a separate zip (`futatsuzuka_distance-<version>.zip`), and the track works without it. Install it the same way as the track, then turn on `futatsuzuka_distance` in Content Manager under Settings, Assetto Corsa, Apps.

## Credits

| What | Source | Terms |
|---|---|---|
| Terrain, road, trees, buildings, colour of the ground | Made from the Tokyo Digital Twin Project point cloud, elevation and aerial photo data for the Tama area (Tokyo Metropolitan Government), [data page](https://www.geospatial.jp/ckan/dataset/tokyopc-tama-2023) | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| Position of the road | © [OpenStreetMap](https://www.openstreetmap.org/copyright) contributors | [ODbL 1.0](https://opendatacommons.org/licenses/odbl/1-0/) |
| Distant hills | Made from [GSI Tiles (elevation tiles)](https://maps.gsi.go.jp/development/ichiran.html), Geospatial Information Authority of Japan | [GSI terms of use](https://www.gsi.go.jp/kikakuchousei/kikakuchousei40182.html) |
| Textures of the road, ground, bark, concrete and walls; fittings on power poles and fences; a covered car; grass | [Poly Haven](https://polyhaven.com/) (textures and models are listed in `src/futatsuzuka/assets.py`; the grass is `grass_medium_01`) | CC0 |
| Leaves | [ambientCG](https://ambientcg.com/) LeafSet014, LeafSet022 and LeafSet024 | CC0 |
| Lettering on signs | Zen Maru Gothic, Copyright 2021 The Zen Maru Gothic Project Authors; Zen Kaku Gothic New, Copyright 2022 The Zen Kaku Gothic Project Authors; M PLUS 1p, Copyright 2016 The M+ Project Authors; M PLUS Rounded 1c, Copyright 2016 The Rounded M+ Project Authors; Mochiy Pop One, Copyright 2020 The Mochiypop Project Authors; Yuji Boku, Copyright 2021 The Yuji Project Authors; Archivo Narrow, Copyright 2019 The Archivo Narrow Project Authors | SIL Open Font License 1.1 |

- If you share or change the track, keep the Tokyo Metropolitan Government, OpenStreetMap and Geospatial Information Authority of Japan credits
- These organisations have not checked or endorsed this track

## Please drive responsibly

This track is for sim racing only. The real Futatsuzuka Pass is a public road used by local people. On public roads, always obey traffic laws and drive safely.

## License

[MIT License](LICENSE) for the programs in this repository. This is an unofficial track and is not affiliated with Kunos Simulazioni.

For developers: [docs/development.md](docs/development.md) (Japanese)
