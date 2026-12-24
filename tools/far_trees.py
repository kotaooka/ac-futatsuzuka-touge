import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from futatsuzuka import looks, trees

SIZE = 512, 1024
HEIGHT = 25.0


def main(blender):
    art, out = ROOT / "cache" / "art", ROOT / "cache" / "branches"
    art.mkdir(parents=True, exist_ok=True)
    for name, image in looks.foliage_sheets(ROOT / "cache").items():
        image.convert("RGBA").save(art / f"{name}.png")
    jobs = []
    for kind, grow in (("conifer", lambda rng, tone: trees.conifer(HEIGHT, rng, rng.uniform(0.28, 0.45), 170)), ("leafy", lambda rng, tone: trees.leafy(HEIGHT, rng, 260, 0.25, tone))):
        for k in range(trees.FAR):
            made = grow(np.random.default_rng(100 + k), k)
            wide = 2 * max(np.abs(part[0][:, [0, 2]]).max() for part in made.values())
            values = {f"{name}_{key}": part[i] for name, part in made.items() for key, i in (("p", 0), ("uv", 1), ("t", 3))}
            np.savez(art / f"{kind}_{k}.npz", names=" ".join(made), height=HEIGHT, width=wide, **values)
            jobs.append((art / f"{kind}_{k}.npz", art, art / f"far_{kind}_{k}.png"))
            print(kind, k, "幅", round(wide, 1))
    running = [subprocess.Popen([blender, "-b", "--factory-startup", "-P", str(ROOT / "tools" / "blender" / "billboard.py"), "--", *map(str, job)], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL) for job in jobs]
    if any(run.wait() for run in running):
        raise SystemExit("Blender が失敗しました")
    for kind in ("conifer", "leafy"):
        sheet = Image.new("RGBA", (SIZE[0] * trees.FAR, SIZE[1]))
        for k in range(trees.FAR):
            sheet.paste(Image.open(art / f"far_{kind}_{k}.png"), (SIZE[0] * k, 0))
        sheet.save(out / f"far_{kind}.png")


if __name__ == "__main__":
    main(sys.argv[1])
