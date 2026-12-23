import json
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from . import loop
from .ailine import beyond, fast_lane, hints, ideal_line, lifted
from .aispline import write_ai
from .cameras import scene_of, sights, write_cameras
from .grid import ORIGIN, ORIGIN_LATLON
from .kn5 import Kn5, Node, write_kn5
from .mesh import to_track

TRACK_ID = "ko_futatsuzuka_pass"
PITS = 4
YEAR = 2026
GATE_OUT = 1.0
APPROACH = 100.0
LAYOUTS = {
    "loop": {
        "title": "Futatsuzuka Pass - Loop",
        "text": "左側車線を下り、Y字路でUターンして左側車線を上り、T字路でUターンして戻る周回。",
        "english": "A lap in the left lane: down to the Y-junction, U-turn, back up, and U-turn at the T-junction.",
        "start": 50.0, "sector": 1300.0, "grid": 43.0, "gap": 7.0, "sign": 1,
    },
    "downhill": {
        "title": "Futatsuzuka Pass - Downhill",
        "text": "T字路からY字路へ下る。",
        "english": "Runs down from the T-junction to the Y-junction.",
        "start": 40.0, "finish": 1300.0, "grid": 30.0, "gap": 7.0, "first": 1.0, "stop": 1345.0, "sign": 1,
    },
    "uphill": {
        "title": "Futatsuzuka Pass - Uphill",
        "text": "Y字路からT字路へ上る。",
        "english": "Climbs from the Y-junction to the T-junction.",
        "start": 1325.0, "finish": 65.0, "grid": 1337.0, "gap": 7.0, "first": 1367.0, "stop": 22.0, "sign": -1,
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
    ("WALL", 0.40, "", 0, 0, 0, 0),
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
    lane = loop.lanes(road, paint)[0 if sign > 0 else 1]
    i = int(np.clip(np.searchsorted(road.s, s), 2, len(road.s) - 3))
    across = road.left[i] - road.right[i]
    f = float((lane[i] - road.right[i]) @ across / (across @ across))
    p, way = place(road, s, f, origin, lift, sign)
    return p, way


def gate(name, road, paint, s, sign, origin, lane):
    i = int(np.searchsorted(road.s, s))
    middle = loop.paint_on(road, paint)[i]
    ends = {"L": road.left[i], "R": road.right[i]}
    if sign < 0:
        ends = {"L": ends["R"], "R": ends["L"]}
    z = road.heights[i].mean()
    _, way = place(road, s, 0.5, origin, 0, sign)
    out = []
    for side, spot in ends.items():
        away = (spot - middle) / np.hypot(*(spot - middle))
        spot = middle if lane and side == "R" else spot + away * GATE_OUT
        out.append(Node(f"{name}_{side}", frame(to_track(np.r_[spot, z + 0.3], origin), way)))
    return out


def layout_nodes(road, paint, name, layout, origin=ORIGIN):
    sign, lap = layout["sign"], name == "loop"
    out = []
    for i in range(PITS):
        s = layout["grid"] - sign * i * layout["gap"]
        p, way = lane_place(road, paint, s, sign, origin, 0.5) if lap else place(road, s, 0.5, origin, 0.5, sign)
        out += [Node(f"AC_PIT_{i}", frame(p, way)), Node(f"AC_START_{i}", frame(p, way))]
        if i == 0:
            out.append(Node("AC_HOTLAP_START_0", frame(p, way)))
    if lap:
        out += gate("AC_TIME_0", road, paint, layout["start"], 1, origin, True)
        out += gate("AC_TIME_1", road, paint, layout["sector"], -1, origin, True)
    else:
        out += gate("AC_AB_START", road, paint, layout["start"], sign, origin, False)
        out += gate("AC_AB_FINISH", road, paint, layout["finish"], sign, origin, False)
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


def draw_map(road, folder, origin, margin=20, size=1600):
    left, right = (to_track(np.c_[e, np.zeros(len(e))], origin)[:, [0, 2]] for e in (road.left, road.right))
    both = np.concatenate([left, right])
    lo, hi = both.min(0) - margin, both.max(0) + margin
    scale = max((hi - lo).max() / size, 0.1)
    w, h = np.ceil((hi - lo) / scale).astype(int)
    big = Image.new("RGBA", (int(w) * 2, int(h) * 2), (0, 0, 0, 0))
    mid = (left + right) / 2
    line = [tuple(p) for p in (mid - lo) / scale * 2]
    ImageDraw.Draw(big).line(line, fill=(255, 255, 255, 255), width=12, joint="curve")
    image = big.resize((int(w), int(h)), Image.LANCZOS)
    image.save(folder / "map.png")
    (folder / "data" / "map.ini").write_text(
        f"[PARAMETERS]\nWIDTH={w}\nHEIGHT={h}\nX_OFFSET={-lo[0]:.4f}\nZ_OFFSET={-lo[1]:.4f}\n"
        f"MARGIN={margin}\nSCALE_FACTOR={scale:.6f}\nDRAWING_SIZE=10\n",
        encoding="ascii",
    )
    return image


def write_track(folder, road, paint, turns, height, room, materials, meshes, textures, extension="", origin=ORIGIN):
    out = Path(folder) / TRACK_ID
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    write_kn5(out / f"{TRACK_ID}_ground.kn5", Kn5(textures, materials, meshes, []))
    scene, marks = scene_of(road, meshes, origin), sights(road, origin)
    for name, layout in LAYOUTS.items():
        data = out / name / "data"
        data.mkdir(parents=True)
        own = f"{TRACK_ID}_{name}.kn5"
        write_kn5(out / own, Kn5({}, [], [], layout_nodes(road, paint, name, layout, origin)))
        (out / f"models_{name}.ini").write_text(
            "\n".join(f"[MODEL_{i}]\nFILE={f}\nPOSITION=0,0,0\nROTATION=0,0,0\n" for i, f in enumerate([f"{TRACK_ID}_ground.kn5", own])),
            encoding="ascii",
        )
        (data / "surfaces.ini").write_text(surfaces_text(), encoding="ascii")
        (data / "lighting.ini").write_text("[LIGHTING]\nSUN_PITCH_ANGLE=45\nSUN_HEADING_ANGLE=45\n", encoding="ascii")
        (data / "groove.ini").write_text("[HEADER]\nGROOVES_NUMBER=0\n", encoding="ascii")
        (data / "crew.ini").write_text("[HEADER]\nVERSION=1\n", encoding="ascii")
        if name == "loop":
            lane = loop.fast_lane(road, paint, turns, layout["start"], height, room, origin)
            shown, length = lifted(lane), float(lane.points["length"][-1] + np.linalg.norm(lane.points["position"][0] - lane.points["position"][-1]))
        else:
            lane = fast_lane(road, layout, origin)
            shown, length = ideal_line(lane, beyond(road, layout, lane, origin)), abs(layout["finish"] - layout["start"])
        write_ai(out / name / "ai" / "fast_lane.ai", lane)
        write_ai(data / "ideal_line.ai", shown)
        (data / "ai_hints.ini").write_text(hints(lane, approach=APPROACH if name == "loop" else 0.0), encoding="ascii")
        write_cameras(data, lane, scene, marks)
        outline = draw_map(road, out / name, origin)
        ui = out / "ui" / name
        ui.mkdir(parents=True)
        outline.thumbnail((355, 200))
        card = Image.new("RGBA", (355, 200), (0, 0, 0, 0))
        card.paste(outline, ((355 - outline.width) // 2, (200 - outline.height) // 2))
        card.save(ui / "outline.png")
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
            "pitboxes": str(PITS),
            "run": "clockwise" if name == "loop" else "a to b",
            "author": "kotaooka",
            "version": version(),
            "url": "https://github.com/kotaooka/ac-futatsuzuka-touge",
        }
        (ui / "ui_track.json").write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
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


def install(source, game, replace=False):
    if game_running():
        raise RuntimeError("Assetto Corsa is running. Close it first. Nothing was changed")
    target = Path(game) / "content" / "tracks" / TRACK_ID
    if not (Path(game) / "content" / "tracks").is_dir():
        raise FileNotFoundError(f"{game} does not look like an Assetto Corsa folder")
    if target.exists():
        if not replace:
            raise FileExistsError(f"{target} already exists. Add --replace to overwrite it")
        shutil.rmtree(target)
    shutil.copytree(source, target)
    forget_lines(game)
    return target
