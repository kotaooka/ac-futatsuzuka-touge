import numpy as np
from embreex.mesh_construction import TriangleMesh
from embreex.rtcore_scene import EmbreeScene

from .grid import ORIGIN

SKY = 900.0


class Floor:
    def __init__(self, meshes, spare=None, origin=ORIGIN):
        base = np.cumsum([0] + [len(m.points) for m in meshes[:-1]])
        points = np.concatenate([m.points for m in meshes]).astype(np.float32)
        tris = np.concatenate([np.asarray(m.triangles, np.int32) + b for m, b in zip(meshes, base, strict=True)]).astype(np.int32)
        self.__setstate__((points, tris, spare, origin))

    def __getstate__(self):
        return self.points, self.tris, self.spare, self.origin

    def __setstate__(self, state):
        self.points, self.tris, self.spare, self.origin = state
        self.scene = EmbreeScene()
        TriangleMesh(self.scene, self.points, self.tris)

    def sample(self, east, north, order=1):
        east, north = np.broadcast_arrays(np.asarray(east, float), np.asarray(north, float))
        x, z = east.ravel() - self.origin[0], self.origin[1] - north.ravel()
        above = np.ascontiguousarray(np.c_[x, np.full(len(x), SKY), z], np.float32)
        down = np.ascontiguousarray(np.tile([0, -1, 0], (len(x), 1)), np.float32)
        got = self.scene.run(above, down, dists=np.full(len(x), 1e4, np.float32), output=1)
        out = np.where(got["primID"].astype(np.int64) >= 0, SKY - got["tfar"], np.nan).reshape(east.shape)
        return out if self.spare is None else np.where(np.isfinite(out), out, self.spare.sample(east, north, order))
