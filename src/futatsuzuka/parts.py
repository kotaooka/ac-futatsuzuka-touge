import numpy as np

from .kn5 import LIMIT, Mesh


def merge(name, material, parts, limit=LIMIT, **options):
    out, group, count = [], [], 0

    def flush():
        if not group:
            return
        base = np.cumsum([0] + [len(g[0]) for g in group[:-1]])
        tris = np.concatenate([g[3] + b for g, b in zip(group, base)])
        points, uv, normal = (np.concatenate([g[i] for g in group]) for i in range(3))
        out.append(Mesh(f"{name}_{len(out):03d}", points, uv, tris, material, normal=normal, **options))
        group.clear()

    for part in parts:
        if count + len(part[0]) > limit:
            flush()
            count = 0
        group.append(part)
        count += len(part[0])
    flush()
    return out


def join(parts):
    base = np.cumsum([0] + [len(p[0]) for p in parts[:-1]])
    return (*(np.concatenate([p[i] for p in parts]) for i in range(3)), np.concatenate([p[3] + b for p, b in zip(parts, base)]))
