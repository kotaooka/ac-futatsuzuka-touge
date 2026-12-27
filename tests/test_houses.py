from pathlib import Path

import numpy as np

from futatsuzuka import houses, structures


def test_no_window_leans_with_the_roof():
    root = Path(__file__).resolve().parents[1] / "data"
    checked = 0
    for name in ("structures.csv", "akigawa/structures.csv"):
        for thing in structures.load(root / name):
            if thing.kind in ("block", "hip", "house"):
                build = {"block": structures.block, "hip": structures.hip, "house": houses.house}[thing.kind]
                made = build(thing)[0]
                for part in made.get("window_pane", []) + made.get("window_glow", []):
                    edges = np.roll(part[0][:4], -1, 0) - part[0][:4]
                    slant = np.minimum(np.abs(edges[:, 1]), np.hypot(edges[:, 0], edges[:, 2]))
                    assert slant.max() < 0.005, (name, thing.style, thing.points[0])
                    checked += 1
    assert checked > 1000


def test_no_window_hood_reaches_up_through_the_eaves():
    ends = np.array([[0.0, 0.0, 0.0], [12.0, 0.0, 0.0]])
    for top in (2.3, 2.6, 3.0, 4.6, 5.4):
        for seed in range(12):
            made = houses.wall_windows(*ends, 0.0, top, "siding", np.random.default_rng(seed), True, None)
            assert all(part[0][:, 1].max() < top for parts in made.values() for part in parts), (top, seed)
