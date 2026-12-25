import numpy as np

from .mesh import inside_polygon


class Side:
    def __init__(self, ring, within):
        self.ring, self.within = np.asarray(ring, float), within

    def holds(self, points):
        return inside_polygon(np.asarray(points, float)[:, :2], self.ring) == self.within

    def only(self, points, tris):
        mine = tris[self.holds(points[:, :2][tris].mean(1))]
        used, fresh = np.unique(mine, return_inverse=True)
        return points[used], fresh.reshape(-1, 3)


class Held:
    def __init__(self, ground, side):
        self.ground, self.side = ground, side

    def sample(self, east, north, order=1):
        out = self.ground.sample(east, north, order)
        spots = np.c_[np.ravel(np.broadcast_to(east, np.shape(out))), np.ravel(np.broadcast_to(north, np.shape(out)))]
        return np.where(self.side.holds(spots).reshape(np.shape(out)), out, np.nan)
