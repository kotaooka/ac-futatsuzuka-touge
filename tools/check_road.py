import math
import pickle
import sys
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from futatsuzuka import fetch, survey
from futatsuzuka.grid import _TO_PLANE, mosaic

CACHE = ROOT / "cache"
TILE = "https://cyberjapandata.gsi.go.jp/xyz/dem1a_png/17/{x}/{y}.png"
F = np.linspace(0.1, 0.9, 9)


def national(east, north):
    lon, lat = _TO_PLANE.transform(east, north, direction="INVERSE")
    x = (lon + 180) / 360 * 2**17
    y = (1 - np.arcsinh(np.tan(np.radians(lat))) / math.pi) / 2 * 2**17
    out = np.full(len(x), np.nan)
    for tx, ty in sorted(set(zip(x.astype(int).tolist(), y.astype(int).tolist()))):
        path = CACHE / "gsi" / f"{tx}_{ty}.png"
        if not path.exists():
            request = urllib.request.Request(TILE.format(x=tx, y=ty), headers={"User-Agent": "futatsuzuka-build/0.1"})
            with urllib.request.urlopen(request, timeout=30) as reply:
                data = reply.read()
            fetch.store(path, lambda file, data=data: file.write(data))
        rgb = np.asarray(Image.open(path).convert("RGB")).astype(int)
        raw = rgb[..., 0] * 65536 + rgb[..., 1] * 256 + rgb[..., 2]
        k = (x.astype(int) == tx) & (y.astype(int) == ty)
        value = raw[((y[k] - ty) * 256).astype(int), ((x[k] - tx) * 256).astype(int)]
        out[k] = np.where(value == 2**23, np.nan, np.where(value < 2**23, value, value - 2**24) * 0.01)
    return out


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    road = pickle.loads((CACHE / "road.pkl").read_bytes())["road"]
    spots, made = road.position(F).reshape(-1, 2), road.surface(F).ravel()
    drop = road.heights[0].mean() - road.heights[-1].mean()
    grade = np.interp(np.arange(0, road.s[-1] - 20, 20), road.s, road.heights.mean(1)) - np.interp(np.arange(20, road.s[-1], 20), road.s, road.heights.mean(1))
    checks = [
        ("長さ m", road.s[-1], 1330 <= road.s[-1] <= 1400),
        ("標高差 m", drop, abs(drop - 54) <= 3),
    ]
    for name, ground, limit in (
        ("東京都 0.25 m との差（95 %）", mosaic(CACHE / "grd25", *survey.box(road.centre, 20)).sample(*spots.T), 0.07),
        ("東京都 0.5 m との差（95 %）", mosaic(CACHE / "grd50", *survey.box(road.centre, 20), 0.5).sample(*spots.T), 0.07),
        ("国土地理院 1 m との差（95 %）", national(*spots.T), 0.5),
    ):
        gap = np.nanpercentile(np.abs(ground - made), 95)
        checks.append((name, gap, gap <= limit))
    for name, value, good in checks:
        print("PASS" if good else "FAIL", name, round(float(value), 3))
    print("幅（5・50・95 %）", np.percentile(road.width, [5, 50, 95]).round(2), "勾配 20 m ごとの最大", round(float(grade.max()) / 20 * 100, 1), "%")
    return int(not all(good for *_, good in checks))


if __name__ == "__main__":
    raise SystemExit(main())
