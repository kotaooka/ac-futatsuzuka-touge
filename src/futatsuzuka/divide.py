import numpy as np

from .grid import ORIGIN
from .mesh import inside_polygon


class Part:
    def only(self, points, tris):
        mine = tris[self.holds(points[:, :2][tris].mean(1))]
        used, fresh = np.unique(mine, return_inverse=True)
        return points[used], fresh.reshape(-1, 3)


class Side(Part):
    def __init__(self, ring, within):
        self.ring, self.within = np.asarray(ring, float), within
        self.rings = [self.ring]

    def holds(self, points):
        return inside_polygon(np.asarray(points, float)[:, :2], self.ring) == self.within


class Rest(Part):
    def __init__(self, *borders, origin=ORIGIN):
        self.rings = [np.asarray(border, float) + origin for border in borders]

    def holds(self, points):
        plan = np.asarray(points, float)[:, :2]
        return ~np.any([inside_polygon(plan, ring) for ring in self.rings], axis=0)


class Held:
    def __init__(self, ground, side):
        self.ground, self.side = ground, side

    def sample(self, east, north, order=1):
        out = self.ground.sample(east, north, order)
        spots = np.c_[np.ravel(np.broadcast_to(east, np.shape(out))), np.ravel(np.broadcast_to(north, np.shape(out)))]
        return np.where(self.side.holds(spots).reshape(np.shape(out)), out, np.nan)
