import json
import pickle
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from scipy.interpolate import LinearNDInterpolator

from futatsuzuka import loop, track
from futatsuzuka.ailine import turning
from futatsuzuka.aispline import read_ai
from futatsuzuka.grid import ORIGIN
from futatsuzuka.kn5 import read_kn5
from futatsuzuka.turning import Car, clearance

BUILT = ROOT / "build" / track.TRACK_ID


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    saved = pickle.loads((ROOT / "cache" / "road.pkl").read_bytes())
    road, paint = saved["road"], saved["paint"]
    shapes = [np.array(v) + ORIGIN for v in json.loads((ROOT / "data" / "junctions.json").read_text(encoding="utf-8")).values()]
    lane = read_ai(BUILT / "loop" / "ai" / "fast_lane.ai")
    p = lane.points["position"].astype(float)
    line = np.c_[p[:, 0] + ORIGIN[0], ORIGIN[1] - p[:, 2]]
    ring = np.concatenate([p[-1:], p, p[:1]])
    radius = turning(ring)[0][1:-1]
    room = clearance(*shapes, np.r_[road.left, road.right[::-1]])
    fine_line, spare = loop.spare_room(line, room, Car())
    in_lane = loop.lane_room(road, paint, line)[2]
    middle = loop.paint_on(road, paint)[np.hypot(*(line[:, None] - road.centre[None, ::4]).transpose(2, 0, 1)).argmin(1) * 4]
    print(f"1 周 {np.linalg.norm(np.diff(np.r_[p, p[:1]], axis=0), axis=1).sum():.0f} m、最小の曲がり {radius.min():.2f} m（5.5 m の車の限界 {loop.tightest(Car()):.2f} m）、舗装の端までの余裕 最小 {spare.min():.2f} m（s={road.s[np.hypot(*(road.centre - fine_line[spare.argmin()]).T).argmin()]:.0f}）")
    print(f"車線の中心からセンターラインまで 最小 {np.hypot(*(line - middle)[in_lane].T).min():.2f} m")
    solid = [m for m in read_kn5(BUILT / f"{track.TRACK_ID}_ground.kn5").meshes if m.name.startswith("1")]
    made = np.concatenate([np.asarray(m.points, float) for m in solid])
    height = LinearNDInterpolator(made[:, [0, 2]], made[:, 1])
    fine = np.concatenate([ring[:-1] + t * np.diff(ring, axis=0) for t in np.arange(0, 1, 0.1)]).reshape(10, -1, 3).transpose(1, 0, 2).reshape(-1, 3)
    z = height(fine[:, 0], fine[:, 2])
    rise = np.abs(np.diff(z)) / np.maximum(np.hypot(*np.diff(fine[:, [0, 2]], axis=0).T), 0.05)
    print(f"線の高さと路面の差 最大 {np.nanmax(np.abs(z - fine[:, 1])) * 100:.1f} cm、15 cm ごとの傾き 最大 {np.nanmax(rise) * 100:.0f} %、路面の無い点 {np.isnan(z).sum()}")
    way = np.roll(line, -1, axis=0) - line
    spin = np.diff(np.unwrap(np.arctan2(way[:, 1], way[:, 0])))
    north = line[:-1, 1] > line[:, 1].mean()
    turns = [np.degrees(spin[side & (radius[:-1] < 8)].sum()) for side in (north, ~north)]
    checks = {"どちらも右回り": max(turns) < -120, "切り返しなしの曲がり": radius.min() >= loop.tightest(Car()), "舗装の中": spare.min() >= 0, "路面の切れ目なし": not np.isnan(z).any(), "段差なし": np.nanmax(rise) < 0.2}
    for name, good in checks.items():
        print("PASS" if good else "FAIL", name)
    return int(not all(checks.values()))


if __name__ == "__main__":
    raise SystemExit(main())
