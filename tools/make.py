import argparse
import os
import pickle
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from futatsuzuka import (
    assets,
    build,
    circuit,
    distance,
    divide,
    drawn,
    fetch,
    fx,
    junction,
    kit,
    land,
    parts,
    roadside,
    structures,
    survey,
    track,
    verge,
    yard,
)
from futatsuzuka.branch import BRANCHES, grown, read, surveyed
from futatsuzuka.grid import ORIGIN, Raster

CACHE = ROOT / "cache"


def shape_road():
    road, lines, dem = survey.build(CACHE, ROOT / "data" / "lanes.csv")
    with open(CACHE / "road.pkl", "wb") as file:
        pickle.dump({"road": road, "paint": lines["centre"], "lines": lines}, file)
    np.savez(CACHE / "dem.npz", a=dem.array, west=dem.west, north=dem.north)
    for name, plan in BRANCHES.items():
        more, more_lines, more_dem = plan.measured(CACHE, ROOT / "data" / name / "lanes.csv")
        with open(CACHE / f"{name}.pkl", "wb") as file:
            pickle.dump({"road": more, "lines": more_lines}, file)
        np.savez(CACHE / f"{name}_dem.npz", a=more_dem.array, west=more_dem.west, north=more_dem.north)
    print(f"長さ {road.s[-1]:.0f} m、標高 {road.heights[0].mean():.1f} → {road.heights[-1].mean():.1f} m、幅の中央値 {np.median(road.width):.2f} m")


def make_track(out):
    began = time.time()
    fetch.require(CACHE)
    saved = pickle.loads((CACHE / "road.pkl").read_bytes())
    d = np.load(CACHE / "dem.npz")
    shapes = list(junction.load(ROOT / "data" / "junctions.json").values())
    dem = junction.calmed(Raster(d["a"], float(d["west"]), float(d["north"]), 0.25), shapes)
    road, paint = junction.joined(saved["road"], dem), saved["paint"]
    surface, rows = (load(ROOT / "data" / f"{name}.csv") for load, name in ((roadside.load_surface, "surface"), (roadside.load, "roadside")))
    side_roads, things = land.load(ROOT / "data" / "paved.csv"), structures.load(ROOT / "data" / "structures.csv")
    for thing in things:
        if thing.kind == "ditch":
            thing.extra["levels"] = yard.levels(thing.points, thing.high, dem, ORIGIN)
            dem = yard.mended(dem, thing.points, thing.high, ORIGIN)
    dem = verge.benched(road, rows, dem)
    everywhere = land.Layered(dem, land.wide(CACHE))
    side_roads = land.reached(side_roads, [*shapes, *(land.outline(kind, knots) for _, kind, knots in side_roads if kind == "brickwalk" or kind.startswith("kerbwalk")), *land.pieces(road)], everywhere)
    akigawa_part = surveyed("akigawa", shapes)
    branches = [akigawa_part, surveyed("circuit", [*shapes, *akigawa_part.shapes], (akigawa_part.ground, everywhere))]
    grounds = [branch.ground for branch in branches]
    rest = divide.Rest(*(plan.BORDER for plan in BRANCHES.values()))
    buildings = [thing.points[:, :2] + ORIGIN for thing in things if thing.kind in ("block", "hip", "house")]
    materials, meshes, textures = build.ground(road, saved["lines"], build.load_dividers(ROOT / "data" / "centreline.csv"), dem, shapes, surface, CACHE, whole_dem=everywhere, others=side_roads, rings=buildings, ditches=[(thing.points, thing.high) for thing in things if thing.kind == "ditch"], side=rest)
    base = drawn.Floor([m for m in meshes if m.name.startswith("1")], everywhere)
    floor = drawn.Floor([m for m in meshes if m.name.startswith("1")] + land.lanes(side_roads, everywhere, shapes=shapes, floor=base), everywhere)
    build.textures(CACHE)
    pool = ProcessPoolExecutor(len(branches))
    waiting = {branch.name: pool.submit(grown, branch, floor, everywhere, CACHE) for branch in branches}
    furniture = build.furnished(road, rows, things, verge.load_marks(ROOT / "data" / "marks.csv"), floor, shapes, kit=kit.load(CACHE), surface=surface, linked=[(branch.road, branch.open) for branch in branches], rim=land.Layered(floor, *grounds))
    ditches = [yard.outline(thing.points, thing.high, 0.5) + ORIGIN for thing in things if thing.kind == "ditch"]
    rings = buildings + structures.views(things, road, rows, ORIGIN) + ditches
    around = build.scenery(road, divide.Held(everywhere, rest), shapes, side_roads, rings, CACHE, rows, floor=floor, buildings=buildings + ditches, poles=build.masts(road, rows, things, floor), lines=build.fences(road, rows, things, floor), beyond=land.Layered(everywhere, *grounds))
    for extra in (furniture, around):
        materials += [m for m in extra[0] if m.name not in {known.name for known in materials}]
        meshes += extra[1]
    textures |= build.textures(CACHE) | build.aerial(CACHE)
    told("峠の形", began)
    ready = {name: job.result() for name, job in waiting.items()}
    pool.shutdown()
    told("ほかの地区の形", began)
    shade = []
    folder = track.write_track(out, road, paint, materials, parts.tiled(meshes), textures, fx.config(fx.mists(road, floor), [lamp for branch in branches for lamp in structures.lamps(branch.things, branch.ground, ORIGIN)]), more={name: (kept.with_suffix(".kn5"), read(kept)) for name, kept in ready.items()}, linked=akigawa_part.road, ground=akigawa_part.ground, linked_paint=akigawa_part.lines["centre"], looped=(branches[1].road, branches[1].lines["centre"]), level=land.Layered(akigawa_part.fine, dem, akigawa_part.ground), beside=[circuit.path(branches[1].road)], shaped=lambda out: shade.append(subprocess.Popen([sys.executable, str(ROOT / "tools" / "vao.py"), str(out)])))
    told("コースのファイル", began)
    if shade[0].wait():
        raise subprocess.CalledProcessError(shade[0].returncode, shade[0].args)
    told("影", began)
    return folder


def told(name, began):
    print(f"{name}：{time.time() - began:.0f} s", flush=True)


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description="二ツ塚峠のトラックを作る")
    parser.add_argument("step", choices=["data", "assets", "road", "track"], help="data：元データの一覧と取得、assets：質感の素材の取得、road：路面を求める、track：コースを書き出す")
    parser.add_argument("--agree", action="store_true", help="東京都の点群データの規約に同意して取得する")
    parser.add_argument("--install", action="store_true", help="環境変数 AC_GAME のフォルダに入れる（同じ名前のコースを置き換える）")
    args = parser.parse_args()
    game = os.environ.get("AC_GAME")
    try:
        if args.step == "track" and args.install:
            if not game:
                sys.exit("環境変数 AC_GAME に Assetto Corsa のフォルダを設定してから、もう一度実行する")
            track.ready(game)
        if args.step == "road":
            shape_road()
        elif args.step == "track":
            folder = make_track(ROOT / "build")
            if args.install:
                print("導入しました：", track.install(folder, game, replace=True).name)
                road = pickle.loads((CACHE / "road.pkl").read_bytes())["road"]
                print("距離の表示：", distance.install(ROOT / "tools" / distance.NAME, road, game).name)
        elif args.step == "assets":
            assets.fetch_all(CACHE)
        elif fetch.run(CACHE, args.agree):
            fetch.fetch_map(CACHE)
    except (fetch.Incomplete, track.Busy, OSError) as error:
        sys.exit(str(error))


if __name__ == "__main__":
    main()
