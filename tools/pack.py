import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from futatsuzuka import pack, track


def main():
    try:
        made = pack.pack(ROOT / "build" / track.TRACK_ID, ROOT / "dist")
    except (OSError, ValueError) as error:
        sys.exit(str(error))
    print(made.name, f"{made.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
