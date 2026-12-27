import ast
import csv
import hashlib
import os
import pickle
from pathlib import Path

import numpy as np

from . import (
    akigawa,
    build,
    circuit,
    cover,
    divide,
    drawn,
    dwelling,
    floors,
    forest,
    hardware,
    junction,
    kit,
    kn5,
    land,
    parts,
    pavement,
    roadside,
    shop,
    structures,
    verge,
)
from .grid import ORIGIN, Raster

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / "cache"
BRANCHES = {"akigawa": akigawa, "circuit": circuit}
FELLED = 1.5
MADE = ("tiles", "areas", "handoff")


class Extension:
    def __init__(self, name, crossing, ends=()):
        self.name = name
        folder = ROOT / "data" / name
        saved = pickle.loads((CACHE / f"{name}.pkl").read_bytes())
        d = np.load(CACHE / f"{name}_dem.npz")
        self.shapes = list(junction.load(folder / "junctions.json").values())
        self.things = [dwelling.converted(thing, saved["road"].centre - ORIGIN) for thing in structures.load(folder / "structures.csv")]
        fine = junction.calmed(Raster(d["a"], float(d["west"]), float(d["north"]), 0.25), [*self.shapes, *crossing])
        for thing in self.things:
            if thing.kind == "store":
                fine = shop.levelled(fine, thing.points[:, :2] + ORIGIN, thing.base)
        fine = land.lidded(fine, land.lids(folder / "lids.csv"))
        fine, self.things = structures.terraced(fine, self.things)
        self.paths = pavement.eased(land.load(folder / "paved.csv"))
        fine = pavement.settled(fine, [knots for _, kind, knots in self.paths if kind in pavement.KINDS])
        strips = [knots for _, kind, knots in self.paths if kind in pavement.KINDS]
        fine = pavement.bermed(fine, strips, [*self.shapes, *crossing, *(structures.strip(thing.extra["slab"], 0.3, 0.6, ORIGIN) for thing in self.things if thing.kind == "masonry")], saved["road"])
        self.road = pavement.lowered(self.plan.fitted(saved["road"], *(ends or [fine])), fine, strips)
        self.lines = self.beside(saved["lines"])
        wide = land.wide(CACHE, area=self.plan.AREA)
        walks = [pavement.outline(knots) + ORIGIN for _, kind, knots in self.paths if kind in pavement.KINDS]
        fine, self.things = floors.settled(fine, self.things, self.road, walks, lambda raster: land.Layered(raster, wide), lanes=[land.outline(kind, knots) for _, kind, knots in self.paths if kind not in (*land.YARDS, "plain") and kind not in pavement.KINDS])
        middle = self.road.centre - ORIGIN
        for thing in self.things:
            if thing.kind == "house":
                thing.extra["far"] = bool(np.hypot(*(middle - thing.points[:, :2].mean(0)).T).min() > dwelling.NEAR_ROAD)
        self.fine = fine
        self.ground = land.Layered(fine, wide)
        self.surface = roadside.load_surface(folder / "surface.csv")
        self.rows = roadside.load(folder / "roadside.csv")
        self.marks = verge.load_marks(folder / "marks.csv")
        self.dividers = build.load_dividers(folder / "centreline.csv")

    def beside(self, lines):
        fronts = [land.dense_edge(np.c_[front, np.zeros(len(front))], 0.1)[:, :2] for front in pavement.fronts(self.paths)]
        if not fronts or self.name != "circuit":
            return lines
        return lines | {name: pavement.kept(lines[name] - ORIGIN, np.concatenate(fronts)) + ORIGIN for name in ("left", "right")}

    @property
    def felled(self):
        table = ROOT / "data" / self.name / "felled.csv"
        if not table.exists():
            return []
        with table.open(encoding="utf-8") as file:
            spots = [(float(row["east"]), float(row["north"])) for row in csv.DictReader(file)]
        return [np.array(spot) + ORIGIN + FELLED * np.array([(-1, -1), (1, -1), (1, 1), (-1, 1)]) for spot in spots]

    @property
    def open(self):
        yards = [knots[:, :2] for _, kind, knots in self.paths if kind in land.PARKED]
        return [*self.shapes, *(yard + ORIGIN for yard in yards + structures.forecourts(self.things))]

    @property
    def plan(self):
        return BRANCHES[self.name]

    def trees(self, everywhere):
        table = ROOT / "data" / self.name / "trees.csv"
        if not table.exists():
            return None
        far = drawn.Floor(land.outer(CACHE, ground=land.Layered(everywhere, self.ground)))
        return forest.reached(forest.load(table), self.ground, far, land.around(CACHE))

    def built(self, home, everywhere):
        plan, side = self.plan, self.plan.side(True)
        road, shapes, rows, things = self.road, self.shapes, self.rows, self.things
        buildings = [thing.points[:, :2] + ORIGIN for thing in things if thing.kind in ("block", "hip", "house", "store", "premises")]
        slabs = [thing.extra["slab"] for thing in things if thing.kind == "masonry"]
        faces = [structures.strip(slab, 0.3, 0.6, ORIGIN) for slab in slabs]
        materials, meshes, textures = build.ground(road, self.lines, self.dividers, self.fine, shapes, self.surface, CACHE, whole_dem=self.ground, rings=buildings + faces, others=[row for row in self.paths if row[1] in land.YARDS], side=side, everywhere=True, area=plan.AREA, faces=[structures.strip(slab, structures.FRONT, 0.05, ORIGIN) for slab in slabs])
        beneath = land.Layered(home, self.ground)
        solid = [m for m in meshes if m.name.startswith("1")]
        yards = [row for row in self.paths if row[1] in land.YARDS]
        floor = drawn.Floor(solid + land.lanes(yards, self.ground, shapes=shapes, floor=drawn.Floor(solid, beneath)), beneath)
        furniture = build.furnished(road, rows, things, self.marks, floor, shapes, kit=kit.load(CACHE), surface=self.surface, rim=False, clear=[pavement.outline(knots) + ORIGIN for _, kind, knots in self.paths if kind in pavement.KINDS])
        rings = buildings + faces + self.felled + structures.yards(things, ORIGIN) + structures.views(things, road, rows, ORIGIN)
        around = build.scenery(road, divide.Held(divide.Held(self.ground, side), divide.Side(np.array(plan.SURVEYED, float) + ORIGIN, True)), shapes, self.paths, rings, CACHE, rows, floor=floor, buildings=buildings, poles=build.masts(road, rows, things, floor), lines=build.fences(road, rows, things, floor), sheets=plan.SHEETS, area=plan.AREA, far=False, trees=self.trees(everywhere), laid=self.ground, seen=True)
        for extra in (furniture, around):
            materials += [m for m in extra[0] if m.name not in {known.name for known in materials}]
            meshes += extra[1]
        meshes = cover.cleared(meshes)
        meshes = parts.tiled(meshes + cover.joined(meshes))
        meshes += seams(floor, getattr(plan, "SEAMS", ()))
        for mesh in meshes:
            mesh.name += f"_{self.name[:2]}"
        akigawa.repainted(materials)
        textures |= build.textures(CACHE) | build.aerial(CACHE, plan.AREA)
        textures = parts.own_names(materials, textures, self.name[:2])
        used = {name for m in materials for name in m.textures.values()}
        return {name: data for name, data in textures.items() if name in used}, materials, meshes


def facing_up(p, tris):
    turn = np.cross(p[tris[:, 1]] - p[tris[:, 0]], p[tris[:, 2]] - p[tris[:, 0]])[:, 1].sum()
    return tris if turn > 0 else tris[:, ::-1]


def seams(floor, lines, wide=0.7, deep=0.035, origin=ORIGIN):
    out = []
    for number, line in enumerate(lines):
        line = land.dense_edge(np.c_[np.array(line, float), np.zeros(len(line))], 0.3)[:, :2]
        way = np.gradient(line, axis=0)
        side = np.c_[-way[:, 1], way[:, 0]] / np.hypot(*way.T)[:, None]
        spots = line[:, None] + side[:, None] * (np.linspace(-wide, wide, 9)[None, :, None])
        level = floor.sample(spots[..., 0] + origin[0], spots[..., 1] + origin[1])
        level = np.min([np.roll(level, k, 1)[:, 1:-1] for k in (-1, 0, 1)], axis=0) - deep
        p = np.c_[spots[:, 1:-1, 0].ravel(), level.ravel(), -spots[:, 1:-1, 1].ravel()]
        out.append(kn5.Mesh(f"SKIRT_SEAM_{number}", p, p[:, [0, 2]] / 4.0, facing_up(p, hardware.lattice(len(line), 7)), "lane", normal=np.tile([0.0, 1.0, 0.0], (len(p), 1)), shadows=False))
    return out


def hashed(hold, thing, known):
    if id(thing) in known:
        hold.update(b"again")
        return
    if isinstance(thing, np.ndarray):
        hold.update(f"{thing.dtype}{thing.shape}".encode() + np.ascontiguousarray(thing).tobytes())
    elif isinstance(thing, (list, tuple)):
        hold.update(f"{type(thing).__name__}{len(thing)}".encode())
        for part in thing:
            hashed(hold, part, known)
    elif isinstance(thing, dict):
        hashed(hold, [part for pair in thing.items() for part in pair], known)
    elif hasattr(thing, "__dict__"):
        known[id(thing)] = thing
        hold.update(type(thing).__name__.encode())
        state = thing.__getstate__()
        hashed(hold, state if isinstance(state, (dict, tuple)) else vars(thing), known)
    else:
        hold.update(repr(thing).encode())


def used(start):
    out, waiting = set(), [Path(start)]
    while waiting:
        path = waiting.pop()
        if path in out or not path.exists():
            continue
        out.add(path)
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.ImportFrom) and node.level:
                names = [node.module.split(".")[0]] if node.module else [name.name for name in node.names]
                waiting += [path.parent / f"{name}.py" for name in names]
            elif isinstance(node, (ast.Import, ast.ImportFrom)) and "futatsuzuka" in ast.unparse(node):
                raise ValueError(f"{path.name}: import the package's own modules with a leading dot")
    return sorted(out)


def stamp(*things, root=ROOT, cache=CACHE):
    hold = hashlib.sha256()
    for path in [*used(root / "src" / "futatsuzuka" / "branch.py"), *sorted((root / "data").glob("*/*"))]:
        if path.is_file():
            hold.update(str(path.relative_to(root)).encode() + path.read_bytes())
    for path in sorted(cache.rglob("*")):
        if path.is_file() and path.relative_to(cache).parts[0] not in MADE and path.suffix != ".pkl":
            size = path.stat()
            hold.update(f"{path.relative_to(cache)}{size.st_size}{size.st_mtime_ns}".encode())
    hashed(hold, things, {})
    return hold.hexdigest()[:24]


def grown(branch, home, everywhere, cache=CACHE):
    folder = Path(cache) / "areas"
    folder.mkdir(parents=True, exist_ok=True)
    kept = folder / f"{branch.name}_{stamp(vars(branch), home, everywhere, cache=Path(cache))}.pkl"
    if not kept.exists():
        textures, materials, meshes = branch.built(home, everywhere)
        kn5.write_kn5(kept.with_suffix(".kn5"), kn5.lean(kn5.Kn5(textures, materials, meshes, [])))
        part = kept.with_suffix(f".{os.getpid()}.part")
        with open(part, "wb") as file:
            pickle.dump(meshes, file, protocol=5)
        part.replace(kept)
    for old in folder.glob(f"{branch.name}_*"):
        if old.stem != kept.stem:
            old.unlink()
    return kept


def read(kept):
    with open(kept, "rb") as file:
        return pickle.load(file)
