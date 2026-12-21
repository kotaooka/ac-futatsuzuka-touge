import argparse
import pickle
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from futatsuzuka import fetch, survey

CACHE = ROOT / "cache"


def shape_road():
    road, paint, dem = survey.build(CACHE, ROOT / "data" / "edges.csv")
    with open(CACHE / "road.pkl", "wb") as file:
        pickle.dump({"road": road, "paint": paint}, file)
    np.savez(CACHE / "dem.npz", a=dem.array, west=dem.west, north=dem.north)
    print(f"長さ {road.s[-1]:.0f} m、標高 {road.heights[0].mean():.1f} → {road.heights[-1].mean():.1f} m、幅の中央値 {np.median(road.width):.2f} m")


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description="二ツ塚峠のトラックを作る")
    parser.add_argument("step", choices=["data", "road"], help="data：元データの一覧と取得、road：路面を求める")
    parser.add_argument("--agree", action="store_true", help="東京都の点群データの規約に同意して取得する")
    args = parser.parse_args()
    try:
        if args.step == "road":
            shape_road()
        elif fetch.run(CACHE, args.agree):
            fetch.fetch_map(CACHE)
    except (fetch.Incomplete, OSError) as error:
        sys.exit(str(error))


if __name__ == "__main__":
    main()
