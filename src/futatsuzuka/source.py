import json

import numpy as np

from .grid import to_plane

ROAD = 93275423
T_JUNCTION = 1081204005
Y_JUNCTION = (35.7526739, 139.2537671)


def load_map(path):
    with open(path, encoding="utf-8") as f:
        elements = json.load(f)["elements"]
    nodes = {e["id"]: (e["lat"], e["lon"]) for e in elements if e["type"] == "node"}
    ways = {e["id"]: e["nodes"] for e in elements if e["type"] == "way"}
    return nodes, ways


def road_line(nodes, ways, way=ROAD, top=T_JUNCTION, bottom=Y_JUNCTION, near=2.0):
    if way not in ways:
        raise ValueError(f"way {way} is not in the map")
    ids = ways[way]
    if ids[-1] == top:
        ids = ids[::-1]
    if ids[0] != top:
        raise ValueError(f"way {way} does not start at the junction {top}")
    line = np.stack(to_plane(*zip(*(nodes[i] for i in ids))), -1)
    gap = np.hypot(*(line - np.array(to_plane(*bottom))).T)
    last = int(gap.argmin())
    if gap[last] > near:
        raise ValueError(f"way {way} does not pass the lower junction")
    return line[: last + 1]


def chained(nodes, ways, pieces, top=T_JUNCTION):
    for way in pieces:
        if way not in ways:
            raise ValueError(f"way {way} is not in the map")
    first = ways[pieces[0]]
    if top not in first:
        raise ValueError(f"way {pieces[0]} does not pass the junction {top}")
    at = first.index(top)
    meets = len(pieces) > 1 and first[0] in (ways[pieces[1]][0], ways[pieces[1]][-1])
    ids = first[at::-1] if meets else first[at:]
    for way in pieces[1:]:
        piece = ways[way]
        if ids[-1] not in (piece[0], piece[-1]):
            raise ValueError(f"way {way} does not meet the one before it")
        ids = ids + (piece[1:] if piece[0] == ids[-1] else piece[-2::-1])
    return np.stack(to_plane(*zip(*(nodes[i] for i in ids))), -1)
