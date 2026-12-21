import shutil
from pathlib import Path

import numpy as np

from .grid import ORIGIN
from .mesh import to_track

NAME = "futatsuzuka_distance"


def centre_text(road, origin=ORIGIN):
    centre, left = (to_track(np.c_[line, np.zeros(len(road.s))], origin) for line in (road.centre, road.left))
    i = len(centre) // 2
    way, side = centre[i + 1] - centre[i - 1], left[i] - centre[i]
    sign = 1.0 if way[0] * side[2] - way[2] * side[0] > 0 else -1.0
    return f"{sign}\n" + "\n".join(f"{p[0]:.2f} {p[2]:.2f} {s:.1f}" for p, s in zip(centre, road.s, strict=True)) + "\n"


def install(source, road, game):
    target = Path(game) / "apps" / "python" / NAME
    target.mkdir(parents=True, exist_ok=True)
    shutil.copy(Path(source) / f"{NAME}.py", target)
    (target / "centre.txt").write_text(centre_text(road), encoding="ascii")
    return target
