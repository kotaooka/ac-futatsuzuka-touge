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
    gorge,
    hardware,
    junction,
    kit,
    kn5,
    land,
    parts,
    pavement,
    plots,
    river,
    roadside,
    shop,
    span,
    structures,
    verge,
    yard,
)
from .grid import ORIGIN, Raster
from .mesh import facing_up

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / "cache"
BRANCHES = {"akigawa": akigawa, "circuit": circuit}
FELLED = 1.5
EVEN = 2.0, 0.7
MADE = ("tiles", "areas", "lands", "handoff")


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
        lids = land.lids(folder / "lids.csv")
        fine = land.lidded(fine, lids)
        rivers = river.load(ROOT / "data" / "rivers.csv")
        fine = river.carved(fine, rivers.values())
        self.rivers = self.streams(rivers)
        paths = pavement.eased(land.load(folder / "paved.csv"))
        self.paths = land.reached(paths, [*self.shapes, *crossing, *(land.outline(kind, knots) for _, kind, knots in paths if kind == "brickwalk" or kind in pavement.KINDS), *land.pieces(saved["road"])], fine)
        level = [(knots[:, :2], land.under(knots[:, :2], lids)) for _, kind, knots in self.paths if kind in land.PARKED]
        fine = junction.calmed(fine, [yard + ORIGIN for yard, own in level if not own], *EVEN)
        fine = junction.calmed(fine, [ring + ORIGIN for ring in structures.forecourts(self.things)], *EVEN)
        fine, self.things = structures.terraced(fine, self.things)
        fine = pavement.levelled(fine, [knots for _, kind, knots in self.paths if kind == "brickwalk"], [*self.shapes, *crossing])
        fine = pavement.settled(fine, [knots for _, kind, knots in self.paths if kind in pavement.KINDS])
        strips = [knots for _, kind, knots in self.paths if kind in pavement.KINDS]
        fine = pavement.bermed(fine, strips, [*self.shapes, *crossing, *(structures.strip(thing.extra["slab"], 0.3, 0.6, ORIGIN) for thing in self.things if thing.kind == "masonry")], saved["road"])
        self.road = pavement.lowered(self.plan.fitted(saved["road"], *(ends or [fine])), fine, strips)
        self.lines = self.beside(saved["lines"])
        wide = land.wide(CACHE, area=self.plan.AREA)
        walks = [pavement.outline(knots) + ORIGIN for _, kind, knots in self.paths if kind in pavement.KINDS]
        laid = [*self.shapes, *crossing, *walks, *floors.corridor(self.road), *(land.outline(kind, knots) for _, kind, knots in self.paths if kind not in pavement.KINDS and kind != "plain"), *(structures.strip(thing.extra["slab"], 1.0, 2.0, ORIGIN) for thing in self.things if thing.kind == "masonry")]
        fine = plots.tidied(fine, self.things, laid, self.road)
        fine = land.lidded(fine, [lid for _, own in level for lid in own])
        fine = junction.rimmed(fine, [yard + ORIGIN for yard, _ in level], [*self.shapes, *crossing, *walks, *floors.corridor(self.road, 0.3)])
        fine = junction.rimmed(fine, [*self.shapes, *crossing], [*walks, *floors.corridor(self.road, 0.3)], deep=1.0)
        fine = junction.seamed(fine, walks, self.shapes, reach=5.0, most=0.45, out=0.25, least=0.2)
        fine = junction.seamed(fine, [yard + ORIGIN for yard, own in level if not own], [*self.shapes, *crossing, *walks])
        fine = junction.seamed(fine, [yard + ORIGIN for yard, own in level if not own], floors.corridor(self.road, 0.3), out=0.25, least=0.04)
        fine = junction.followed(fine, [yard.outline(t.points[:, :2], t.high) + ORIGIN for t in self.things if t.kind == "apron" and t.style.startswith("paver")], walks)
        fine = gorge.propped(fine, self.things, self.kept, self.road)
        fine, self.things = floors.settled(fine, self.things, self.road, walks, lambda raster: land.Layered(raster, wide), lanes=[land.outline(kind, knots) for _, kind, knots in self.paths if kind not in (*land.YARDS, "plain") and kind not in pavement.KINDS])
        fine, self.things = plots.fronted(structures.backed(fine, self.things), self.things, walks, self.road)
        middle = self.road.centre - ORIGIN
        for thing in self.things:
            if thing.kind == "house":
                thing.extra["far"] = bool(np.hypot(*(middle - thing.points[:, :2].mean(0)).T).min() > dwelling.NEAR_ROAD)
        fine = pavement.tucked(fine, strips)
        self.fine = fine
        self.ground = land.Layered(fine, wide)
        self.gaps = gorge.gaps(self.things)
        self.below = land.Layered(river.carved(gorge.beneath(fine, self.things, self.kept), rivers.values()), wide)
        self.surface = roadside.load_surface(folder / "surface.csv")
        self.rows = roadside.trimmed(self.road, roadside.load(folder / "roadside.csv"), [*self.shapes, *crossing])
        self.marks = verge.load_marks(folder / "marks.csv")
        self.dividers = build.load_dividers(folder / "centreline.csv")

    def beside(self, lines):
        fronts = [land.dense_edge(np.c_[front, np.zeros(len(front))], 0.1)[:, :2] for front in pavement.fronts(self.paths)]
        if not fronts or self.name != "circuit":
            return lines
        return lines | {name: pavement.kept(lines[name] - ORIGIN, np.concatenate(fronts)) + ORIGIN for name in ("left", "right")}

    def streams(self, rivers, split=-1000.0):
        north = {name: line[:, 1] > split for name, line in rivers.items()}
        kept = {name: line[north[name]] if self.name == "akigawa" else line[np.convolve(~north[name], [1, 1], "same") > 0] for name, line in rivers.items()}
        return {name: line for name, line in kept.items() if len(line) > 1}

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
    def kept(self):
        return [*self.shapes, *(land.outline(kind, knots) for _, kind, knots in self.paths if kind in land.YARDS), *(pavement.outline(knots) + ORIGIN for _, kind, knots in self.paths if kind in pavement.KINDS)]

    @property
    def brooks(self):
        near = (self.road.centre - ORIGIN)[:, :2]
        spots = [river.close(line, near) + ORIGIN for line in self.rivers.values()]
        return [some for some in spots if len(some)]

    @property
    def opened(self):
        return [(gap.ring + ORIGIN, gorge.sheet(gap, self.below, self.kept)) for gap in self.gaps]

    @property
    def plan(self):
        return BRANCHES[self.name]

    def trees(self, everywhere):
        table = ROOT / "data" / self.name / "trees.csv"
        if not table.exists():
            return None
        far = drawn.Floor(land.outer(CACHE, ground=land.Layered(everywhere, self.ground)))
        spots, kind, near = forest.load(table)
        clear = forest.off(np.c_[spots[:, :2], np.arange(len(spots))], homes() + [strip for line in self.rivers.values() for strip in river.strips(line)], 1.0)[:, 2].astype(int)
        return forest.reached((spots[clear], kind[clear], near[clear]), self.ground, far, land.around(CACHE))

    def built(self, home, everywhere):
        plan, side = self.plan, self.plan.side(True)
        road, shapes, rows, things = self.road, self.shapes, self.rows, self.things
        buildings = [thing.points[:, :2] + ORIGIN for thing in things if thing.kind in ("block", "hip", "house", "store", "premises")]
        slabs = [thing.extra["slab"] for thing in things if thing.kind == "masonry"]
        faces = [structures.strip(slab, 0.3, 0.6, ORIGIN) for slab in slabs]
        materials, meshes, textures = build.ground(road, self.lines, self.dividers, self.fine, shapes, self.surface, CACHE, whole_dem=self.ground, rings=buildings + faces, others=[row for row in self.paths if row[1] in land.YARDS], side=side, everywhere=True, area=plan.AREA, faces=[structures.strip(slab, structures.FRONT, structures.CAPPED, ORIGIN) for slab in slabs], below=self.opened, brooks=self.brooks)
        beneath = land.Layered(home, self.ground)
        solid = [m for m in meshes if m.name.startswith("1")]
        yards = [row for row in self.paths if row[1] in land.YARDS]
        lower = drawn.Floor(solid + land.lanes(yards, self.ground, shapes=shapes, floor=drawn.Floor(solid, beneath)), beneath)
        paved = build.sheets_of(self.paths, self.ground, ORIGIN, lower, shapes, road)
        floor = drawn.Floor(solid + [mesh for mesh in paved if mesh.name.startswith("1")], beneath)
        furniture = build.furnished(road, rows, things, self.marks, floor, shapes, kit=kit.load(CACHE), surface=self.surface, rim=False, clear=[pavement.outline(knots) + ORIGIN for _, kind, knots in self.paths if kind in pavement.KINDS])
        rings = homes() + [strip for line in self.rivers.values() for strip in river.strips(line, 0.5)] + [ring + ORIGIN for ring in [*span.outlines(things, 0.4), *(gap.ring for gap in self.gaps)]] + faces + self.felled + structures.yards(things, ORIGIN) + structures.views(things, road, rows, ORIGIN)
        around = build.scenery(road, divide.Held(divide.Held(self.ground, side), divide.Side(np.array(plan.SURVEYED, float) + ORIGIN, True)), shapes, self.paths, rings, CACHE, rows, floor=floor, buildings=buildings, poles=build.masts(road, rows, things, floor), lines=build.fences(road, rows, things, floor), sheets=plan.SHEETS, area=plan.AREA, far=False, trees=self.trees(everywhere), paved=paved, seen=True)
        for extra in (furniture, around):
            materials += [m for m in extra[0] if m.name not in {known.name for known in materials}]
            meshes += extra[1]
        meshes = parts.tiled(cover.sealed(meshes))
        middle = (road.centre - ORIGIN)[:, :2]
        bare = drawn.Floor([m for m in meshes if m.name.startswith("1GROUND")], self.below)
        rocks = []
        for name, line in self.rivers.items():
            meshes += river.surface(name, line, bare, middle)
            rocks += river.stones(line, river.crossed(line, middle), bare)
        walls = [part for gap in self.gaps for part in gorge.abutments(gap, floor, self.below)]
        meshes += parts.merge("1WALL_ABUTMENT", "wall_concrete", walls) if walls else []
        meshes += parts.merge("RIVER_STONES", "crag", rocks) if rocks else []
        materials += [build.material(name) for name in ("water", "face_cobble", "crag", "wall_concrete") if name not in {known.name for known in materials}]
        meshes += seams(floor, getattr(plan, "SEAMS", ()))
        for mesh in meshes:
            mesh.name += f"_{self.name[:2]}"
        akigawa.repainted(materials)
        textures |= build.textures(CACHE) | build.aerial(CACHE, plan.AREA)
        textures = parts.own_names(materials, textures, self.name[:2])
        used = {name for m in materials for name in m.textures.values()}
        return {name: data for name, data in textures.items() if name in used}, materials, meshes


def homes(data=ROOT / "data"):
    kinds = ("block", "hip", "house", "store", "premises", "office")
    tables = [data / "structures.csv", *(data / name / "structures.csv" for name in BRANCHES)]
    return [thing.points[:, :2] + ORIGIN for table in tables for thing in structures.load(table) if thing.kind in kinds and len(thing.points) > 3]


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


def surveyed(name, crossing, ends=(), cache=CACHE):
    folder = Path(cache) / "lands"
    folder.mkdir(parents=True, exist_ok=True)
    inputs = [*(Path(cache) / f"{one}.pkl" for one in BRANCHES), *sorted((ROOT / "data").glob("*.*"))]
    roads = [hashlib.sha256(path.read_bytes()).hexdigest() for path in inputs]
    kept = folder / f"{name}_{stamp(name, list(crossing), list(ends), roads, cache=Path(cache))}.pkl"
    if kept.exists():
        return read(kept)
    made = Extension(name, crossing, ends)
    part = kept.with_suffix(f".{os.getpid()}.part")
    with open(part, "wb") as file:
        pickle.dump(made, file, protocol=5)
    part.replace(kept)
    for old in sorted(folder.glob(f"{name}_*.pkl"), key=lambda path: path.stat().st_mtime)[:-3]:
        old.unlink(missing_ok=True)
    return made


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
