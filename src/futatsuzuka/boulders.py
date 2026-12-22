import numpy as np
from scipy.spatial import cKDTree

COUNT = 4
GAP = 0.16


def seeds(count=COUNT, seed=11):
    rng = np.random.default_rng(seed)
    grid = (np.stack(np.meshgrid(np.arange(count), np.arange(count)), -1).reshape(-1, 2) + 0.5 + rng.uniform(-0.32, 0.32, (count * count, 2))) / count
    shifts = np.stack(np.meshgrid([-1, 0, 1], [-1, 0, 1]), -1).reshape(-1, 2)
    return (grid[None] + shifts[:, None]).reshape(-1, 2)


TREE = cKDTree(seeds())


def field(u, v):
    u, v = np.broadcast_arrays(np.asarray(u, float), np.asarray(v, float))
    a, b = 2 * np.pi * u.ravel(), 2 * np.pi * v.ravel()
    wu = u.ravel() + 0.02 * np.sin(3 * b + 1.3) + 0.012 * np.sin(7 * b + 5 * a + 0.4)
    wv = v.ravel() + 0.02 * np.sin(3 * a + 2.1) + 0.012 * np.sin(6 * a - 7 * b + 2.2)
    d, i = TREE.query(np.c_[wu % 1, wv % 1], k=2)
    height = np.sin(np.clip((d[:, 1] - d[:, 0]) / GAP, 0, 1) * np.pi / 2) ** 0.7
    return height.reshape(u.shape), (i[:, 0] % (COUNT * COUNT)).reshape(u.shape)
