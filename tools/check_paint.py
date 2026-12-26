import argparse
import re
import sys
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from futatsuzuka.kn5 import read_kn5

ROOT = Path(__file__).resolve().parents[1]
PAINT = re.compile(r"LINE_(?!SIDE_grate|SIDE_kerb)|OBJ_(white|yellow|road_lemon|navi)_")
LIDS = re.compile(r"OBJ_(gutter_\w+?|grate|manhole)_\d|LINE_SIDE_grate|1KERB_WALK|OBJ_kerb_(plain|stone|walk)")


def pieces(models, wanted):
    out = []
    for model in models:
        for mesh in model.meshes:
            if not wanted.match(mesh.name):
                continue
            p = np.asarray(mesh.points, float)
            t = np.asarray(mesh.triangles, np.int64).reshape(-1, 3)
            out.append((re.sub(r"_\d+(_\w+)*$", "", mesh.name), p[t]))
    return out


def sprinkle(tris, gap=0.06):
    a, b, c = tris[:, 0], tris[:, 1], tris[:, 2]
    count = np.clip(np.ceil(np.maximum(np.linalg.norm(b - a, axis=1), np.linalg.norm(c - a, axis=1)) / gap), 1, 40).astype(int)
    out = []
    for n in np.unique(count):
        u, v = (g.ravel() for g in np.meshgrid((np.arange(n) + 0.33) / n, (np.arange(n) + 0.33) / n))
        inside = u + v < 1
        k = count == n
        out.append((a[k][:, None] + (b - a)[k][:, None] * u[inside, None] + (c - a)[k][:, None] * v[inside, None]).reshape(-1, 3))
    return np.concatenate(out)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--build", type=Path, default=ROOT / "build")
    args = parser.parse_args()
    bad = 0
    for part in ("ground", "downhill", "akigawa", "circuit"):
        for file in args.build.glob(f"*/*_{part}.kn5"):
            model = read_kn5(file)
            lids = {}
            for name, tris in pieces([model], LIDS):
                flat = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
                flat = tris[np.abs(flat[:, 1]) > 0.9 * np.linalg.norm(flat, axis=1)]
                if len(flat):
                    lids.setdefault(name, []).append(sprinkle(flat))
            paint = [sprinkle(tris) for _, tris in pieces([model], PAINT)]
            if not lids or not paint:
                continue
            tree = cKDTree(np.concatenate(paint))
            for name, spots in lids.items():
                spots = np.concatenate(spots)
                hit = tree.query(spots, distance_upper_bound=0.05, workers=-1)[0] < 0.05
                if hit.any():
                    places = np.unique(np.round(spots[hit][:, [0, 2]] * [1, -1] / 4) * 4, axis=0)
                    bad += len(places)
                    print(f"{part} {name}：{hit.sum()} 点、{len(places)} か所", places[:12].astype(int).tolist())
    print(f"側溝、ふた、縁石に重なる標示：{bad} か所")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
