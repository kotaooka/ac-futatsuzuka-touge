import zipfile
from pathlib import Path

import laspy
import numpy as np
from scipy.spatial import cKDTree


def crop_sheet(path, line, radius, chunk=4_000_000):
    tree = cKDTree(line)
    lo, hi = line.min(0) - radius, line.max(0) + radius
    parts = []
    with zipfile.ZipFile(path) as z:
        name = next(n for n in z.namelist() if n.lower().endswith(".las"))
        target = Path(path).with_suffix(".las")
        with z.open(name) as src, open(target, "wb") as dst:
            while block := src.read(1 << 24):
                dst.write(block)
    try:
        with laspy.open(target) as reader:
            for pts in reader.chunk_iterator(chunk):
                x, y = np.asarray(pts.x), np.asarray(pts.y)
                near = (x > lo[0]) & (x < hi[0]) & (y > lo[1]) & (y < hi[1])
                idx = np.nonzero(near)[0]
                if not len(idx):
                    continue
                d, _ = tree.query(np.c_[x[idx], y[idx]], distance_upper_bound=radius)
                idx = idx[np.isfinite(d)]
                parts.append(
                    np.c_[
                        x[idx],
                        y[idx],
                        np.asarray(pts.z)[idx],
                        np.asarray(pts.intensity)[idx],
                        np.asarray(pts.classification)[idx],
                        np.asarray(pts.return_number)[idx],
                        np.asarray(pts.number_of_returns)[idx],
                    ]
                )
    finally:
        target.unlink(missing_ok=True)
    return np.concatenate(parts) if parts else np.zeros((0, 7))
