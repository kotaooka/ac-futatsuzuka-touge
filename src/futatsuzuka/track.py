import json
import shutil
import subprocess
import sys
import tomllib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from . import lane as lanes
from . import lap as laps
from .ailine import beyond, hints, ideal_line
from .aispline import write_ai
from .cameras import Scene, scene_of, sights, write_cameras
from .grid import ORIGIN, ORIGIN_LATLON
from .kn5 import Kn5, Node, lean, write_kn5
from .mesh import to_track

TRACK_ID = "ko_futatsuzuka_pass"
PITS = 4
CARD = (355, 200)
JOIN = 80.0
START_MARK = (255, 122, 26, 255)
YEAR = 2026
GATE_OUT = 1.0
PIT_EDGE = 1.2
EXIT = [(-1431.0, -1441.0), (-1436.0, -1432.0), (-1443.0, -1419.5), (-1450.0, -1407.5), (-1456.0, -1399.5), (-1459.6, -1393.0), (-1460.0, -1389.0)]
ENTRY = [(-1437.5, -1393.0), (-1434.0, -1402.0), (-1429.0, -1411.5), (-1424.2, -1420.5), (-1425.0, -1426.0), (-1430.5, -1428.5), (-1436.5, -1426.0), (-1440.5, -1421.0), (-1450.0, -1407.5), (-1456.0, -1399.5), (-1459.6, -1393.0), (-1460.0, -1389.0)]
VISIT = [("far", 1, 22.0, 3050.0), ("far", -1, 3050.0, 2990.0), ("yard", ENTRY), ("far", -1, 2978.0, 34.0)]
TOWN_IN = [(-1313.8, -1536.0), (-1329.0, -1525.4), (-1342.2, -1515.4), (-1357.9, -1503.0), (-1374.4, -1490.4), (-1390.2, -1473.6), (-1405.6, -1455.9), (-1415.6, -1438.9), (-1425.6, -1421.9), (-1433.6, -1406.9), (-1439.8, -1395.6)]
TOWN_OUT = [(-1436.7, -1393.0), (-1430.4, -1405.1), (-1422.4, -1420.1), (-1412.4, -1437.1), (-1402.4, -1454.1), (-1387.8, -1471.4), (-1371.6, -1487.6), (-1356.1, -1500.0), (-1339.8, -1512.6), (-1327.0, -1522.6), (-1312.2, -1532.4)]
ROUND = [("loop", -1, 3052.0, 10.0), ("yard", TOWN_IN), ("yard", TOWN_OUT), ("loop", 1, 10.0, 3052.0)]
SIGHTS = [(-1446.0, -1413.0), (-1459.0, -1390.0), (-10.0, 533.0)]
LAYOUTS = {
    "downhill": {
        "title": "Futatsuzuka Pass - Downhill",
        "text": "T字路からY字路へ、左側車線を下る。",
        "english": "Runs down the left lane from the T-junction to the Y-junction.",
        "start": 40.0, "finish": 1300.0, "grid": 30.0, "gap": 7.0, "first": 1.0, "stop": 1345.0, "sign": 1,
        "halt": 4, "tour": [*VISIT, ("home", 1, 16.0, 1345.0), *ROUND],
    },
    "uphill": {
        "title": "Futatsuzuka Pass - Uphill",
        "text": "Y字路からT字路へ、左側車線を上る。",
        "english": "Climbs the left lane from the Y-junction to the T-junction.",
        "start": 1325.0, "finish": 65.0, "grid": 1337.0, "gap": 7.0, "first": 1367.0, "stop": 22.0, "sign": -1, "halt": 4,
        "tour": [*ROUND, ("home", -1, 1367.0, 20.0), *VISIT],
    },
    "kayakubo": {
        "title": "Futatsuzuka Pass - Kayakubo",
        "text": "かやくぼ交差点のそばの駐車場の 18 枠から出て、秋川街道と二ツ塚峠を自由に走る。オンラインのフリー走行向け。計測は二ツ塚峠の下りだけ。",
        "english": "Free roam from the 18 bays of the car park by the Kayakubo junction, 3 km down the main road from the T-junction. Made for online cruising. Only the downhill run of the pass is timed.",
        "start": 40.0, "finish": 1300.0, "grid": 30.0, "gap": 7.0, "first": 1.0, "stop": 1345.0, "sign": 1,
        "spots": [
            (-1436.2, -1446.8, 60.6), (-1437.6, -1444.4, 60.6), (-1438.9, -1441.9, 60.6), (-1440.3, -1439.5, 60.6),
            (-1441.65, -1437.1, 60.6),
            (-1440.5, -1433.2, 60.6), (-1441.9, -1430.7, 60.6), (-1443.3, -1428.3, 60.6), (-1446.0, -1423.4, 60.6),
            (-1447.4, -1421.0, 60.6), (-1448.8, -1418.6, 60.6), (-1450.2, -1416.2, 60.6), (-1451.5, -1413.7, 60.6),
            (-1452.9, -1411.3, 60.6), (-1461.2, -1409.5, 0.0), (-1458.4, -1409.5, 0.0), (-1426.3, -1443.1, 331.6),
            (-1423.0, -1441.4, 329.8),
        ],
        "tour": [
            ("yard", EXIT), ("far", -1, 2978.0, 34.0), ("home", 1, 16.0, 1345.0), *ROUND, ("home", -1, 1352.0, 16.0), ("far", 1, 34.0, 3050.0), ("far", -1, 3050.0, 2990.0),
        ],
    },
    "full_lap": {
        "title": "Futatsuzuka Pass - Full Lap",
        "text": "秋川街道から二ツ塚峠を下り、永田橋通りを通って戻る 1 周 7.6 km。道幅をいっぱいに使う周回レース向け。",
        "english": "A 7.6 km lap for circuit racing: up the main road, down the pass and back along Nagatabashi-dori, using the whole width of the road.",
        "line": ("far", 2760.0), "sign": -1, "grid": 2768.0, "gap": 7.0, "pits": 12, "hotlap": 2910.0,
        "sectors": [("home", 40.0, 1), ("home", 1300.0, 1)],
        "lap": [("home", 1, 16.0, 1330.0), ("mouth", (29.5, -566.0), (33.6, -573.5)), ("loop", -1, 3030.0, 10.0), ("yard", TOWN_IN, TOWN_OUT), ("far", -1, 2965.0, 45.0)],
    },
    "full_lap_reverse": {
        "title": "Futatsuzuka Pass - Full Lap Reverse",
        "text": "Full Lap の逆回り。永田橋通りから二ツ塚峠を上り、秋川街道を下って戻る 1 周 7.6 km。",
        "english": "The Full Lap the other way round: along Nagatabashi-dori, up the pass and back down the main road. 7.6 km a lap, using the whole width of the road.",
        "line": ("far", 2790.0), "sign": 1, "grid": 2782.0, "gap": 7.0, "pits": 12, "hotlap": 2640.0,
        "sectors": [("home", 1300.0, -1), ("home", 40.0, -1)],
        "lap": [("home", -1, 1330.0, 16.0), ("far", 1, 45.0, 2965.0), ("yard", TOWN_OUT, TOWN_IN), ("loop", 1, 10.0, 3030.0), ("mouth", (33.6, -573.5), (29.5, -566.0))],
    },
}
ROOT = Path(__file__).resolve().parents[2]
PREVIEWS = ROOT / "data"
CREDITS_ENGLISH = (
    "Terrain and road: made from the point cloud, elevation and aerial photo data of the Tokyo Digital Twin Project for the Tama area (Tokyo Metropolitan Government, CC BY 4.0). "
    "Road position: © OpenStreetMap contributors (ODbL 1.0). "
    "Distant hills: made from the Geospatial Information Authority of Japan elevation tiles (https://maps.gsi.go.jp/development/ichiran.html)."
)
CREDITS = (
    "地形・道路：東京都デジタルツイン実現プロジェクト 多摩地域点群データ（標高・点群・航空写真。東京都、CC BY 4.0）を加工して作成。"
    "道路の位置：© OpenStreetMap contributors（ODbL 1.0）。"
    "遠くの山：国土地理院 地理院タイル（標高タイル、https://maps.gsi.go.jp/development/ichiran.html）を加工して作成。"
)
SURFACES = (
    ("ROAD", 0.96, "", 0, 1, 0, 0),
    ("GUTTER", 0.92, "", 0, 1, 0, 0),
    ("KERB", 0.90, "kerb.wav", 0, 1, 0.1, 0.15),
    ("MANHOLE", 0.88, "", 0, 1, 0, 0.25),
    ("SEAM", 0.96, "", 0, 1, 0, 0.12),
    ("GROUND", 0.60, "grass.wav", 1, 0, 0.4, 0.8),
)


def frame(position, forward):
    z = np.asarray(forward, float) / np.linalg.norm(forward)
    x = np.cross([0, 1, 0], z)
    x /= np.linalg.norm(x)
    m = np.eye(4, dtype=np.float32)
    m[0, :3], m[1, :3], m[2, :3], m[3, :3] = x, np.cross(z, x), z, position
    return m


def place(road, s, fraction, origin, lift=0.0, sign=1):
    i = int(np.clip(np.searchsorted(road.s, s), 2, len(road.centre) - 3))
    f = np.array([fraction])
    xy, z = road.position(f)[:, 0], road.surface(f)[:, 0]
    p = to_track(np.c_[xy[i - 2 : i + 3], z[i - 2 : i + 3]], origin)
    return p[2] + [0, lift, 0], sign * (p[4] - p[0])


def lane_place(road, paint, s, sign, origin, lift=0.0):
    lane = lanes.lanes(road, paint)[0 if sign > 0 else 1]
    i = int(np.clip(np.searchsorted(road.s, s), 2, len(road.s) - 3))
    across = road.left[i] - road.right[i]
    f = float((lane[i] - road.right[i]) @ across / (across @ across))
    p, way = place(road, s, f, origin, lift, sign)
    return p, way


def gate(name, road, s, sign, origin):
    i = int(np.searchsorted(road.s, s))
    middle = road.centre[i]
    ends = {"L": road.left[i], "R": road.right[i]}
    if sign < 0:
        ends = {"L": ends["R"], "R": ends["L"]}
    z = road.heights[i].mean()
    _, way = place(road, s, 0.5, origin, 0, sign)
    out = []
    for side, spot in ends.items():
        away = (spot - middle) / np.hypot(*(spot - middle))
        out.append(Node(f"{name}_{side}", frame(to_track(np.r_[spot + away * GATE_OUT, z + 0.3], origin), way)))
    return out


def parked(layout, ground, origin=ORIGIN):
    out = []
    for x, y, facing in layout["spots"]:
        z = float(ground.sample(np.array([x + ORIGIN[0]]), np.array([y + ORIGIN[1]]))[0])
        a = np.radians(facing)
        out.append((to_track(np.array([[x + ORIGIN[0], y + ORIGIN[1], z + 0.5]]), origin)[0], np.array([np.sin(a), 0.0, -np.cos(a)])))
    return out


def spots_of(ground, origin=ORIGIN):
    spots = np.array(SIGHTS, float) + origin
    return to_track(np.c_[spots, ground.sample(spots[:, 0], spots[:, 1])], origin)


def lap_nodes(roads, layout, origin=ORIGIN):
    name, at = layout["line"]
    road, sign = roads[name][0], layout["sign"]
    out = []
    for i in range(layout["pits"]):
        s = layout["grid"] - sign * i * layout["gap"]
        k = int(np.searchsorted(road.s, s))
        side = PIT_EDGE / np.hypot(*(road.left[k] - road.right[k]))
        out += [Node(f"AC_PIT_{i}", frame(*place(road, s, side, origin, 0.5, sign))), Node(f"AC_START_{i}", frame(*place(road, s, 0.5, origin, 0.5, sign)))]
    out.append(Node("AC_HOTLAP_START_0", frame(*place(road, layout["hotlap"], 0.5, origin, 0.5, sign))))
    for i, (where, s, way) in enumerate([(name, at, sign), *layout["sectors"]]):
        out += gate(f"AC_TIME_{i}", roads[where][0], s, way, origin)
    return out


def layout_nodes(road, paint, layout, origin=ORIGIN, ground=None):
    sign = layout["sign"]
    out = []
    if "spots" in layout:
        places = parked(layout, ground, origin)
    else:
        places = [lane_place(road, paint, layout["grid"] - sign * i * layout["gap"], sign, origin, 0.5) for i in range(PITS)]
    for i, (p, way) in enumerate(places):
        out += [Node(f"AC_PIT_{i}", frame(p, way)), Node(f"AC_START_{i}", frame(p, way))]
        if i == 0:
            out.append(Node("AC_HOTLAP_START_0", frame(p, way)))
    out += gate("AC_AB_START", road, layout["start"], sign, origin)
    out += gate("AC_AB_FINISH", road, layout["finish"], sign, origin)
    return out


def surfaces_text():
    rows = []
    for i, (key, grip, wav, dirt, valid, height, shake) in enumerate(SURFACES):
        rows.append(
            f"[SURFACE_{i}]\nKEY={key}\nFRICTION={grip}\nDAMPING={0.05 if dirt >= 0.4 else 0}\n"
            f"WAV={wav}\nWAV_PITCH={1.3 if wav == 'kerb.wav' else 0}\nFF_EFFECT={'1' if shake else 'NULL'}\nDIRT_ADDITIVE={dirt}\n"
            f"IS_VALID_TRACK={valid}\nBLACK_FLAG_TIME=0\nSIN_HEIGHT={height * 0.02:.3f}\n"
            f"SIN_LENGTH={0.5 if height else 0}\nIS_PITLANE=0\nVIBRATION_GAIN={shake}\n"
            f"VIBRATION_LENGTH={1.5 if shake else 0}\n"
        )
    return "\n".join(rows)


def middles(roads, origin):
    lines = [to_track(np.c_[(road.left + road.right) / 2, np.zeros(len(road.left))], origin)[:, [0, 2]] for road in roads]
    if len(lines) > 1:
        gap = np.hypot(*(lines[1] - lines[0][0]).T)
        if gap.min() < JOIN:
            lines[0] = np.concatenate([lines[1][[gap.argmin()]], lines[0]])
    return lines


def card(lines, timed, start, size=CARD, margin=14, fine=6, arrows=()):
    points = np.concatenate(lines)
    low, high = points.min(0), points.max(0)
    scale = ((np.array(size) - 2 * margin) / np.maximum(high - low, 1)).min()
    shift = (np.array(size) - (high - low) * scale) / 2

    def spots(line):
        return [tuple(p) for p in ((np.asarray(line) - low) * scale + shift) * fine]

    big = Image.new("RGBA", (size[0] * fine, size[1] * fine), (0, 0, 0, 0))
    draw = ImageDraw.Draw(big)
    for line in lines:
        draw.line(spots(line), fill=(255, 255, 255, 130), width=round(2.2 * fine), joint="curve")
    draw.line(spots(timed), fill=(255, 255, 255, 255), width=round(3.6 * fine), joint="curve")
    x, y = spots([start])[0]
    for reach, colour in ((7.5, (255, 255, 255, 255)), (5.5, START_MARK)):
        draw.ellipse([x - reach * fine, y - reach * fine, x + reach * fine, y + reach * fine], fill=colour)
    path = np.array(spots(timed)) / fine
    run = np.r_[0, np.cumsum(np.hypot(*np.diff(path, axis=0).T))]
    for share in arrows:
        tail, tip = (np.array([np.interp(share * run[-1] + k, run, path[:, j]) for j in (0, 1)]) for k in (-6.0, 6.0))
        way = (tip - tail) / np.hypot(*(tip - tail))
        side = np.array([-way[1], way[0]]) * 6.5
        draw.polygon([tuple(p * fine) for p in (tip + way * 2, tail + side, tail - side)], fill=START_MARK)
    return big.resize(size, Image.LANCZOS)


def drawn_flat(paths, origin):
    return [to_track(np.c_[path, np.zeros(len(path))], origin)[:, [0, 2]] for path in paths]


def draw_map(roads, folder, origin, beside=(), margin=20, size=1600):
    lines = [*middles(roads, origin), *drawn_flat(beside, origin)]
    both = np.concatenate([to_track(np.c_[e, np.zeros(len(e))], origin)[:, [0, 2]] for road in roads for e in (road.left, road.right)] + drawn_flat(beside, origin))
    lo, hi = both.min(0) - margin, both.max(0) + margin
    scale = max((hi - lo).max() / size, 0.1)
    w, h = np.ceil((hi - lo) / scale).astype(int)
    big = Image.new("RGBA", (int(w) * 2, int(h) * 2), (0, 0, 0, 0))
    for mid in lines:
        ImageDraw.Draw(big).line([tuple(p) for p in (mid - lo) / scale * 2], fill=(255, 255, 255, 255), width=12, joint="curve")
    image = big.resize((int(w), int(h)), Image.LANCZOS)
    image.save(folder / "map.png")
    (folder / "data" / "map.ini").write_text(
        f"[PARAMETERS]\nWIDTH={w}\nHEIGHT={h}\nX_OFFSET={-lo[0]:.4f}\nZ_OFFSET={-lo[1]:.4f}\n"
        f"MARGIN={margin}\nSCALE_FACTOR={scale:.6f}\nDRAWING_SIZE=10\n",
        encoding="ascii",
    )
    return image


def write_lines(out, road, paint, meshes, origin=ORIGIN, linked=None, linked_paint=None, ground=None, looped=None):
    touring = linked is not None
    made = {}
    for name, layout in offered(looped).items():
        data = out / name / "data"
        if "lap" in layout:
            lane = laps.fast_lap({"home": (road, paint), "far": (linked, linked_paint), "loop": looped}, layout, ground, origin, laps.barriers(meshes))
        elif touring:
            lane = lanes.tour((road, paint), (linked, linked_paint), looped, layout, ground, origin)
        else:
            lane = lanes.fast_lane(road, paint, layout, origin)
        write_ai(out / name / "ai" / "fast_lane.ai", lane)
        write_ai(data / "ideal_line.ai", laps.ideal(lane) if "lap" in layout else ideal_line(lane, None if touring else beyond(road, layout, lane, origin)))
        (data / "ai_hints.ini").write_text(hints(lane), encoding="ascii")
        made[name] = lane
    if touring:
        marks = np.concatenate([sights(road, origin), spots_of(ground, origin)])
        scene = Scene(meshes, np.concatenate([lane.points["position"] for lane in made.values()]))
    else:
        marks, scene = sights(road, origin), scene_of(road, meshes, origin)
    with ThreadPoolExecutor(len(made)) as pool:
        list(pool.map(lambda name: write_cameras(out / name / "data", made[name], scene, marks), made))


def offered(looped):
    return {name: layout for name, layout in LAYOUTS.items() if looped or "lap" not in layout}


def write_track(folder, road, paint, materials, meshes, textures, extension="", origin=ORIGIN, more=None, linked=None, ground=None, linked_paint=None, beside=(), shaped=None, looped=None, level=None):
    out = Path(folder) / TRACK_ID
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    write_kn5(out / f"{TRACK_ID}_ground.kn5", lean(Kn5(textures, materials, meshes, [])))
    models = [f"{TRACK_ID}_ground.kn5"]
    for tag, (written, _) in (more or {}).items():
        models.append(f"{TRACK_ID}_{tag}.kn5")
        shutil.copyfile(written, out / models[-1])
    lined = level or ground
    for name, layout in offered(looped).items():
        ring = laps.fast_lap({"home": (road, paint), "far": (linked, linked_paint), "loop": looped}, layout, lined, origin, laps.barriers([*meshes, *(mesh for _, theirs in (more or {}).values() for mesh in theirs)])) if "lap" in layout else None
        nodes = lap_nodes({"home": (road, paint), "far": (linked, linked_paint)}, layout, origin) if ring else layout_nodes(road, paint, layout, origin, ground)
        data = out / name / "data"
        data.mkdir(parents=True)
        own = f"{TRACK_ID}_{name}.kn5"
        write_kn5(out / own, Kn5({}, [], [], nodes))
        (out / f"models_{name}.ini").write_text(
            "\n".join(f"[MODEL_{i}]\nFILE={f}\nPOSITION=0,0,0\nROTATION=0,0,0\n" for i, f in enumerate([*models, own])),
            encoding="ascii",
        )
        (data / "surfaces.ini").write_text(surfaces_text(), encoding="ascii")
        (data / "lighting.ini").write_text("[LIGHTING]\nSUN_PITCH_ANGLE=45\nSUN_HEADING_ANGLE=45\n", encoding="ascii")
        (data / "groove.ini").write_text("[HEADER]\nGROOVES_NUMBER=0\n", encoding="ascii")
        (data / "crew.ini").write_text("[HEADER]\nVERSION=1\n", encoding="ascii")
        roads = [road] if linked is None else [linked, road]
        draw_map(roads, out / name, origin, beside)
        ui = out / "ui" / name
        ui.mkdir(parents=True)
        lines = middles(roads, origin)
        if ring:
            timed, length = laps.ring(ring), float(ring.points["length"][-1])
        else:
            first, last = sorted((layout["start"], layout["finish"]))
            timed, length = lines[-1][(road.s >= first) & (road.s <= last)], last - first
        card([*lines, *drawn_flat(beside, origin)], timed, nodes[0].matrix[3][[0, 2]], arrows=(0.2, 0.55, 0.85) if ring else ()).save(ui / "outline.png")
        preview(name).save(ui / "preview.png")
        info = {
            "name": layout["title"],
            "description": (
                f"Futatsuzuka Pass in Hinode, Tokyo. {layout['english']}<br><br>{CREDITS_ENGLISH}<br><br>"
                f"東京都日の出町の二ツ塚峠。{layout['text']}<br><br>{CREDITS}"
            ),
            "tags": ["japan", "touge", "tokyo", "hinode", "lidar"],
            "geotags": [str(v) for v in ORIGIN_LATLON],
            "country": "Japan",
            "city": "Hinode, Tokyo",
            "year": YEAR,
            "length": f"{length:.0f}",
            "width": f"{np.percentile(road.width, 5):.1f}-{np.percentile(road.width, 95):.1f}",
            "pitboxes": str(len(layout.get("spots", range(layout.get("pits", PITS))))),
            "run": "circuit" if ring else "a to b",
            "author": "kotaooka",
            "version": version(),
            "url": "https://github.com/kotaooka/ac-futatsuzuka-touge",
        }
        (ui / "ui_track.json").write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    if shaped:
        shaped(out)
    write_lines(out, road, paint, [*meshes, *(mesh for _, theirs in (more or {}).values() for mesh in theirs)], origin, linked, linked_paint, level or ground, looped)
    if extension:
        (out / "extension").mkdir()
        (out / "extension" / "ext_config.ini").write_text(extension, encoding="utf-8")
    return out


def version():
    return tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]["version"]


def preview(name):
    picture = PREVIEWS / f"preview_{name}.png"
    if not picture.exists():
        return Image.new("RGB", (355, 200), (40, 60, 45))
    return Image.open(picture).convert("RGB").resize((355, 200), Image.LANCZOS)


def game_running():
    if sys.platform != "win32":
        return False
    listing = subprocess.run(["tasklist", "/FI", "IMAGENAME eq acs.exe"], capture_output=True, check=True)
    return b"acs.exe" in listing.stdout


def forget_lines(game):
    for folder in ("ai_alt_lanes", "ai_grids", "ai_payloads"):
        for path in (Path(game) / "cache" / folder).glob(f"{TRACK_ID}_*"):
            path.unlink()


class Busy(RuntimeError):
    pass


def ready(game):
    if game_running():
        raise Busy("Assetto Corsa is running. Close it first. Nothing was changed")
    if not (Path(game) / "content" / "tracks").is_dir():
        raise FileNotFoundError(f"{game} does not look like an Assetto Corsa folder")


def install(source, game, replace=False):
    ready(game)
    target = Path(game) / "content" / "tracks" / TRACK_ID
    made, old = target.with_name(f"{TRACK_ID}.new"), target.with_name(f"{TRACK_ID}.old")
    if old.exists() and not target.exists():
        old.rename(target)
    if target.exists() and not replace:
        raise FileExistsError(f"{target} already exists. Add --replace to overwrite it")
    for rest in (made, old):
        if rest.exists():
            shutil.rmtree(rest)
    try:
        shutil.copytree(source, made)
        if target.exists():
            target.rename(old)
        try:
            made.rename(target)
        except OSError:
            if old.exists():
                old.rename(target)
            raise
    finally:
        if made.exists():
            shutil.rmtree(made)
    forget_lines(game)
    if old.exists():
        shutil.rmtree(old)
    return target
