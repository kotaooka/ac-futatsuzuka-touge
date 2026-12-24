import pickle
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from futatsuzuka import pack, track


def main():
    try:
        road = pickle.loads((ROOT / "cache" / "road.pkl").read_bytes())["road"]
        made = [pack.pack(ROOT / "build" / track.TRACK_ID, ROOT / "dist"), pack.pack_app(road, ROOT / "dist")]
    except (OSError, ValueError) as error:
        sys.exit(str(error))
    for path in made:
        print(path.name, f"{path.stat().st_size / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
