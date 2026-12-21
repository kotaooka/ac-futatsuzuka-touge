import argparse
import os
import pickle
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from futatsuzuka import (
    assets,
    build,
    distance,
    fetch,
    junction,
    kit,
    land,
    loop,
    roadside,
    structures,
    survey,
    track,
    verge,
)
from futatsuzuka.grid import ORIGIN, Raster
from futatsuzuka.turning import clearance

CACHE = ROOT / "cache"


def shape_road():
    road, lines, dem = survey.build(CACHE, ROOT / "data" / "lanes.csv")
    with open(CACHE / "road.pkl", "wb") as file:
        pickle.dump({"road": road, "paint": lines["centre"], "lines": lines}, file)
    np.savez(CACHE / "dem.npz", a=dem.array, west=dem.west, north=dem.north)
    print(f"長さ {road.s[-1]:.0f} m、標高 {road.heights[0].mean():.1f} → {road.heights[-1].mean():.1f} m、幅の中央値 {np.median(road.width):.2f} m")


def make_track(out):
    saved, turns = (pickle.loads((CACHE / name).read_bytes()) for name in ("road.pkl", "turns.pkl"))
    d = np.load(CACHE / "dem.npz")
    shapes = list(junction.load(ROOT / "data" / "junctions.json").values())
    dem = junction.calmed(Raster(d["a"], float(d["west"]), float(d["north"]), 0.25), shapes)
    road, paint = junction.joined(saved["road"], dem), saved["paint"]
    room = clearance(*shapes, np.r_[road.left, road.right[::-1]])
    surface, rows = (load(ROOT / "data" / f"{name}.csv") for load, name in ((roadside.load_surface, "surface"), (roadside.load, "roadside")))
    side_roads, things = land.load(ROOT / "data" / "paved.csv"), structures.load(ROOT / "data" / "structures.csv")
    others = [land.outline(kind, knots) for _, kind, knots in side_roads]
    everywhere = land.Layered(dem, land.wide(CACHE))
    materials, meshes, textures = build.ground(road, saved["lines"], build.load_dividers(ROOT / "data" / "centreline.csv"), dem, shapes, surface, CACHE, whole_dem=everywhere, others=others)
    furniture = build.furnished(road, rows, things, verge.load_marks(ROOT / "data" / "marks.csv"), everywhere, shapes, kit=kit.load(CACHE))
    rings = [thing.points[:, :2] + ORIGIN for thing in things if thing.kind in ("block", "hip")] + structures.views(things, road, rows, ORIGIN)
    around = build.scenery(road, everywhere, shapes, side_roads, rings, CACHE, rows)
    for extra in (furniture, around):
        materials += [m for m in extra[0] if m.name not in {known.name for known in materials}]
        meshes += extra[1]
    textures |= build.textures(CACHE) | build.aerial(CACHE)
    best = {name: loop.best_turn(turns, name) for name in "ty"}
    return track.write_track(out, road, paint, best, lambda line: dem.sample(line[:, 0], line[:, 1]), room, materials, meshes, textures)


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description="二ツ塚峠のトラックを作る")
    parser.add_argument("step", choices=["data", "assets", "road", "track"], help="data：元データの一覧と取得、assets：質感の素材の取得、road：路面を求める、track：コースを書き出す")
    parser.add_argument("--agree", action="store_true", help="東京都の点群データの規約に同意して取得する")
    parser.add_argument("--install", action="store_true", help="環境変数 AC_GAME のフォルダに入れる（同じ名前のコースを置き換える）")
    args = parser.parse_args()
    try:
        if args.step == "road":
            shape_road()
        elif args.step == "track":
            folder = make_track(ROOT / "build")
            if args.install:
                print("導入しました：", track.install(folder, os.environ["AC_GAME"], replace=True).name)
                road = pickle.loads((CACHE / "road.pkl").read_bytes())["road"]
                print("距離の表示：", distance.install(ROOT / "tools" / distance.NAME, road, os.environ["AC_GAME"]).name)
        elif args.step == "assets":
            assets.fetch_all(CACHE)
        elif fetch.run(CACHE, args.agree):
            fetch.fetch_map(CACHE)
    except (fetch.Incomplete, OSError) as error:
        sys.exit(str(error))


if __name__ == "__main__":
    main()
