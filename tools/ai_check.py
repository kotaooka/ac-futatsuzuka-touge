import pickle
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from futatsuzuka import lane as lanes
from futatsuzuka import track
from futatsuzuka.aispline import read_ai
from futatsuzuka.grid import ORIGIN

HALF = 0.85


def from_centre(saved, sign, spots):
    road, middle = saved["road"], lanes.paint_on(saved["road"], saved["paint"]) - ORIGIN
    i = np.concatenate([np.hypot(*(part[:, None] - middle[None]).transpose(2, 0, 1)).argmin(1) for part in np.array_split(spots, 8)])
    out = (road.left - road.right)[i] * sign
    return ((spots - middle[i]) * out).sum(1) / np.hypot(*out.T)


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    layout, log = sys.argv[1:3]
    lane = read_ai(ROOT / "build" / track.TRACK_ID / layout / "ai" / "fast_lane.ai").points["position"].astype(float)
    saved = pickle.loads((ROOT / "cache" / "road.pkl").read_bytes())
    rows = np.loadtxt(log, delimiter=",")
    for car in np.unique(rows[:, 1]):
        r = rows[(rows[:, 1] == car) & (rows[:, 0] > 5)]
        t, at, kmh, hit, out, laps, last = (r[:, k] for k in (0, 2, 3, 4, 12, 13, 15))
        jumps = np.flatnonzero(np.abs(np.diff(at)) > 0.02)
        away = np.hypot(*(r[:, None, [5, 7]] - lane[None, :, [0, 2]]).transpose(2, 0, 1)).min(1)
        moving = kmh > 3
        print(f"車 {int(car)}：進み {at[0]:.3f} → {at[-1]:.3f}、周回 {int(laps.max())}、最高 {kmh.max():.0f} km/h、線からのずれ 95 % {np.percentile(away, 95):.2f} m・最大 {away.max():.2f} m")
        print(f"  位置の飛び {len(jumps)} 回、接触 {(np.diff((hit >= 0).astype(int)) > 0).sum()} 回、3 輪以上が外 {(out >= 3).sum() * 0.2:.1f} 秒、止まっていた時間 {(~moving).sum() * 0.2:.1f} 秒、傷 {r[-1, 8:12].max():.1f}")
        ended = np.flatnonzero(laps > 0)
        run = r[: ended[0]] if len(ended) else r
        if "lap" not in track.LAYOUTS[layout]:
            beside = from_centre(saved, track.LAYOUTS[layout]["sign"], np.c_[run[:, 5], -run[:, 7]])
            print(f"  計測の終わりまで：センターラインから車の中心まで 最小 {beside.min():.2f} m、車体がはみ出した時間 {(beside < HALF).sum() * 0.2:.1f} 秒")
        if r.shape[1] > 16:
            print(f"  上下の揺れ 中央 {np.median(r[moving, 16]):.2f} G・99 % {np.percentile(r[moving, 16], 99):.2f} G")
            for k in np.argsort(-r[:, 16] * moving)[:8]:
                print(f"    揺れ {r[k, 16]:.2f} G t={t[k]:.0f} {at[k]:.3f} 速さ {kmh[k]:.0f} km/h 位置 {r[k, 5]:.1f}, {-r[k, 7]:.1f}")
        if r.shape[1] > 18:
            print(f"  1 コマの時間 平均 {r[moving, 17].mean():.1f} ms、遅いコマ 99 % {np.percentile(r[moving, 18], 99):.1f} ms")
        for k in jumps[:8]:
            print(f"    飛び t={t[k]:.0f} {at[k]:.3f} → {at[k + 1]:.3f} 位置 {r[k, 5]:.1f}, {r[k, 7]:.1f}")
        for k in np.flatnonzero(np.diff(laps) > 0):
            print(f"  {int(laps[k + 1])} 周目の終わり t={t[k + 1]:.0f}、位置 {at[k + 1]:.3f}、ラップ {last[min(k + 5, len(last) - 1)] / 1000:.2f} 秒")


if __name__ == "__main__":
    main()
