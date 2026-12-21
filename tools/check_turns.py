import json
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from futatsuzuka.grid import ORIGIN
from futatsuzuka.loop import BACK
from futatsuzuka.turning import Car, clearance, fits, turn_back

CACHE = ROOT / "cache"
NEEDED = 5.5
TRIED = (5.5, 5.75, 6.0, 7.0)
NAMES = {"t": "T字路", "y": "Y字路"}


def lanes(name):
    saved = pickle.loads((CACHE / "road.pkl").read_bytes())
    road, paint = saved["road"], saved["paint"]
    shape = np.array(json.loads((ROOT / "data" / "junctions.json").read_text(encoding="utf-8"))[name]) + ORIGIN
    at = BACK[name] if name == "t" else road.s[-1] - BACK[name]
    i = int(np.searchsorted(road.s, at))
    middle = paint[np.hypot(*(paint - road.centre[i]).T).argmin()]
    way = road.centre[i + 4] - road.centre[i - 4]
    down = float(np.arctan2(way[1], way[0]))
    left, right = (road.left[i] + middle) / 2, (road.right[i] + middle) / 2
    downhill, uphill = (*left, down), (*right, down + (np.pi if name == "t" else -np.pi))
    room = clearance(shape, np.r_[road.left, road.right[::-1]])
    return room, *((uphill, downhill) if name == "t" else (downhill, uphill))


def tried(job):
    name, turn = job
    room, start, goal = lanes(name)
    car = Car(turn=turn)
    path = turn_back(room, start, goal, car)
    return name, turn, path, fits(room, start, car) and fits(room, goal, car)


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    good = True
    found = {}
    with ProcessPoolExecutor(4) as pool:
        for name, turn, path, ends in pool.map(tried, [(n, t) for n in NAMES for t in TRIED]):
            found[name, turn] = path
            if turn == NEEDED:
                good &= path is not None
            print("PASS" if path is not None else "FAIL" if turn == NEEDED else "--", NAMES[name], f"最小回転半径 {turn} m", f"両端の姿勢 {'可' if ends else '不可'}")
    with open(CACHE / "turns.pkl", "wb") as file:
        pickle.dump(found, file)
    return int(not good)


if __name__ == "__main__":
    raise SystemExit(main())
