import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from futatsuzuka import fetch

CACHE = ROOT / "cache"


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description="二ツ塚峠のトラックを作る")
    parser.add_argument("step", choices=["data"], help="data：元データの一覧と取得")
    parser.add_argument("--agree", action="store_true", help="東京都の点群データの規約に同意して取得する")
    args = parser.parse_args()
    try:
        if fetch.run(CACHE, args.agree):
            fetch.fetch_map(CACHE)
    except (fetch.Incomplete, OSError) as error:
        sys.exit(str(error))


if __name__ == "__main__":
    main()
