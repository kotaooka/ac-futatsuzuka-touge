import argparse
import os
import pickle
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from futatsuzuka import (
    akigawa,
    assets,
    build,
    distance,
    divide,
    drawn,
    fetch,
    forest,
    fx,
    junction,
    kit,
    land,
    parts,
    pavement,
    roadside,
    shop,
    structures,
    survey,
    track,
    verge,
    yard,
)
from futatsuzuka.grid import ORIGIN, Raster

CACHE = ROOT / "cache"


def shape_road():
    road, lines, dem = survey.build(CACHE, ROOT / "data" / "lanes.csv")
    with open(CACHE / "road.pkl", "wb") as file:
        pickle.dump({"road": road, "paint": lines["centre"], "lines": lines}, file)
    np.savez(CACHE / "dem.npz", a=dem.array, west=dem.west, north=dem.north)
    more, more_lines, more_dem = akigawa.measured(CACHE, ROOT / "data" / "akigawa" / "lanes.csv")
    with open(CACHE / "akigawa.pkl", "wb") as file:
        pickle.dump({"road": more, "lines": more_lines}, file)
    np.savez(CACHE / "akigawa_dem.npz", a=more_dem.array, west=more_dem.west, north=more_dem.north)
    print(f"長さ {road.s[-1]:.0f} m、標高 {road.heights[0].mean():.1f} → {road.heights[-1].mean():.1f} m、幅の中央値 {np.median(road.width):.2f} m")


class Extension:
    def __init__(self, home, crossing):
        folder = ROOT / "data" / "akigawa"
        saved = pickle.loads((CACHE / "akigawa.pkl").read_bytes())
        d = np.load(CACHE / "akigawa_dem.npz")
        self.shapes = list(junction.load(folder / "junctions.json").values())
        self.things = structures.load(folder / "structures.csv")
        fine = junction.calmed(Raster(d["a"], float(d["west"]), float(d["north"]), 0.25), [*self.shapes, *crossing])
        for thing in self.things:
            if thing.kind == "store":
                fine = shop.levelled(fine, thing.points[:, :2] + ORIGIN, thing.base)
        self.paths = land.load(folder / "paved.csv")
        fine = pavement.settled(fine, [knots for _, kind, knots in self.paths if kind in pavement.KINDS])
        self.road, self.lines = akigawa.fitted(saved["road"], fine), saved["lines"]
        self.fine = fine
        self.ground = land.Layered(fine, land.wide(CACHE, area=akigawa.AREA))
        self.surface = roadside.load_surface(folder / "surface.csv")
        self.rows = roadside.load(folder / "roadside.csv")
        self.marks = verge.load_marks(folder / "marks.csv")
        self.dividers = build.load_dividers(folder / "centreline.csv")

    def trees(self, everywhere):
        far = drawn.Floor(land.outer(CACHE, ground=land.Layered(everywhere, self.ground)))
        return forest.reached(forest.load(ROOT / "data" / "akigawa" / "trees.csv"), self.ground, far, land.around(CACHE))

    def built(self, home, everywhere):
        side = akigawa.side(True)
        road, shapes, rows, things = self.road, self.shapes, self.rows, self.things
        buildings = [thing.points[:, :2] + ORIGIN for thing in things if thing.kind in ("block", "hip", "house", "store")]
        materials, meshes, textures = build.ground(road, self.lines, self.dividers, self.fine, shapes, self.surface, CACHE, whole_dem=self.ground, rings=buildings, others=[row for row in self.paths if row[1] in ("lot", "gravel")], side=side, everywhere=True, area=akigawa.AREA)
        beneath = land.Layered(home, self.ground)
        solid = [m for m in meshes if m.name.startswith("1")]
        yards = [row for row in self.paths if row[1] in ("lot", "gravel")]
        floor = drawn.Floor(solid + land.lanes(yards, self.ground, shapes=shapes, floor=drawn.Floor(solid, beneath)), beneath)
        furniture = build.furnished(road, rows, things, self.marks, floor, shapes, kit=kit.load(CACHE), surface=self.surface, rim=False, clear=[pavement.outline(knots) + ORIGIN for _, kind, knots in self.paths if kind in pavement.KINDS])
        rings = buildings + structures.views(things, road, rows, ORIGIN)
        around = build.scenery(road, divide.Held(divide.Held(self.ground, side), divide.Side(np.array(akigawa.SURVEYED, float) + ORIGIN, True)), shapes, self.paths, rings, CACHE, rows, floor=floor, buildings=buildings, poles=build.masts(road, rows, things, floor), lines=build.fences(road, rows, things, floor), sheets=akigawa.SHEETS, area=akigawa.AREA, far=False, trees=self.trees(everywhere), seen=True)
        for extra in (furniture, around):
            materials += [m for m in extra[0] if m.name not in {known.name for known in materials}]
            meshes += extra[1]
        meshes = parts.tiled(meshes)
        for mesh in meshes:
            mesh.name += "_ak"
        akigawa.repainted(materials)
        textures |= build.textures(CACHE) | build.aerial(CACHE, akigawa.AREA)
        textures = parts.own_names(materials, textures, "ak")
        used = {name for m in materials for name in m.textures.values()}
        return {name: data for name, data in textures.items() if name in used}, materials, meshes


def make_track(out):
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
    extension = Extension(dem, shapes)
    buildings = [thing.points[:, :2] + ORIGIN for thing in things if thing.kind in ("block", "hip", "house")]
    materials, meshes, textures = build.ground(road, saved["lines"], build.load_dividers(ROOT / "data" / "centreline.csv"), dem, shapes, surface, CACHE, whole_dem=everywhere, others=side_roads, rings=buildings, ditches=[(thing.points, thing.high) for thing in things if thing.kind == "ditch"], side=akigawa.side(False))
    base = drawn.Floor([m for m in meshes if m.name.startswith("1")], everywhere)
    floor = drawn.Floor([m for m in meshes if m.name.startswith("1")] + land.lanes(side_roads, everywhere, shapes=shapes, floor=base), everywhere)
    furniture = build.furnished(road, rows, things, verge.load_marks(ROOT / "data" / "marks.csv"), floor, shapes, kit=kit.load(CACHE), surface=surface, linked=[(extension.road, extension.shapes)], rim=land.Layered(floor, extension.ground))
    ditches = [yard.outline(thing.points, thing.high, 0.5) + ORIGIN for thing in things if thing.kind == "ditch"]
    rings = buildings + structures.views(things, road, rows, ORIGIN) + ditches
    around = build.scenery(road, divide.Held(everywhere, akigawa.side(False)), shapes, side_roads, rings, CACHE, rows, floor=floor, buildings=buildings + ditches, poles=build.masts(road, rows, things, floor), lines=build.fences(road, rows, things, floor), beyond=land.Layered(everywhere, extension.ground))
    for extra in (furniture, around):
        materials += [m for m in extra[0] if m.name not in {known.name for known in materials}]
        meshes += extra[1]
    textures |= build.textures(CACHE) | build.aerial(CACHE)
    folder = track.write_track(out, road, paint, materials, parts.tiled(meshes), textures, fx.config(fx.mists(road, floor), structures.lamps(extension.things, extension.ground, ORIGIN)), more={"akigawa": extension.built(floor, everywhere)}, linked=extension.road, ground=extension.ground, linked_paint=extension.lines["centre"])
    subprocess.run([sys.executable, str(ROOT / "tools" / "vao.py"), str(folder)], check=True)
    return folder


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
