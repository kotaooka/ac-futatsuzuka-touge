from itertools import pairwise

import numpy as np

from .parts import join

UP = np.array([0.0, 1.0, 0.0])
SLAB = 0.12
BEAM_TOP = 0.75
BEAM_HIGH = 0.35
BEAM_DEEP = 0.052
VALLEY = 0.008
SHEET = 0.006
SPLICE = 4.0
POST_RADIUS = 0.057
POST_TOP = 0.70
POST_BACK = 0.1
END_POST = 0.35
BEAM_BAND = (0.02, 0.48)
POST_BAND = (0.555, 0.94)
PLAIN = (0.37, 0.496)
KNOTS = np.array([[0.0, 0.004], [0.06, BEAM_DEEP], [0.095, BEAM_DEEP], [0.145, VALLEY], [0.205, VALLEY], [0.255, BEAM_DEEP], [0.29, BEAM_DEEP], [BEAM_HIGH, 0.004]])
STEEL_HIGH = 2.0


def wound(p, uv, n, t):
    face = np.cross(p[t[:, 1]] - p[t[:, 0]], p[t[:, 2]] - p[t[:, 0]])
    t = t[np.linalg.norm(face, axis=1) > 1e-12]
    face = np.cross(p[t[:, 1]] - p[t[:, 0]], p[t[:, 2]] - p[t[:, 0]])
    flip = (face * n[t].mean(1)).sum(1) < 0
    t[flip] = t[flip][:, ::-1]
    return p, uv, n, t


def lattice(rows, cols):
    i = np.arange(rows * cols).reshape(rows, cols)
    a, b, c, d = i[:-1, :-1].ravel(), i[:-1, 1:].ravel(), i[1:, 1:].ravel(), i[1:, :-1].ravel()
    return np.concatenate([np.c_[a, b, c], np.c_[a, c, d]])


def doubled(points, triangles, near=1e-3):
    corners = np.round(np.asarray(points, float)[triangles] / near).astype(np.int64)
    order = np.lexsort((corners[..., 2], corners[..., 1], corners[..., 0]), axis=1)
    keys = np.take_along_axis(corners, order[..., None], 1).reshape(len(corners), 9)
    _, where, count = np.unique(keys, axis=0, return_inverse=True, return_counts=True)
    return count[where.ravel()] > 1


def slab(low, high, thick=SLAB):
    low, high = np.asarray(low, float), np.asarray(high, float)
    count = len(low)
    way = unit(np.diff(low, axis=0) * [1, 0, 1])
    closed = count > 3 and np.allclose(low[0], low[-1])
    before = np.r_[way[-1:] if closed else way[:1], way]
    after = np.r_[way, way[:1] if closed else way[-1:]]
    side = unit(np.cross(unit(before + after), UP))
    turn = np.maximum((side * np.cross(after, UP)).sum(1, keepdims=True), 0.5)
    out = side * thick / 2 / turn
    points = np.concatenate([np.stack([low + out * k, high + out * k], 1).reshape(-1, 3) for k in (1, -1)])
    normals = np.concatenate([np.repeat(side * k, 2, 0) for k in (1, -1)])
    i, far = 2 * np.arange(count - 1), 2 * count
    faces = [(np.c_[i, i + 1, i + 3, i + 2], side[:-1]), (np.c_[i, i + 1, i + 3, i + 2] + far, -side[:-1]), (np.c_[i + 1, i + 3, i + 3 + far, i + 1 + far], np.tile(UP, (count - 1, 1)))]
    if not closed:
        faces += [(np.array([[0, 1, far + 1, far]]), -way[:1]), (np.array([[0, 1, far + 1, far]]) + far - 2, way[-1:])]
    quads, looks = np.concatenate([f for f, _ in faces]), np.concatenate([n for _, n in faces])
    triangles = np.concatenate([quads[:, [0, 1, 2]], quads[:, [0, 2, 3]]])
    looks = np.r_[looks, looks]
    face = np.cross(points[triangles[:, 1]] - points[triangles[:, 0]], points[triangles[:, 2]] - points[triangles[:, 0]])
    wrong = (face * looks).sum(1) < 0
    triangles[wrong] = triangles[wrong][:, ::-1]
    return points, np.zeros((len(points), 2)), normals, triangles[np.linalg.norm(face, axis=1) > 1e-9]


def unit(v):
    v = np.asarray(v, float)
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def frame(axis):
    axis = unit(axis)
    side = np.cross(UP, axis)
    side = unit(side) if np.linalg.norm(side) > 1e-6 else np.array([1.0, 0.0, 0.0])
    return axis, side, np.cross(axis, side)


def profile_normals(radius, reach):
    dr, dz = np.diff(radius), np.diff(reach)
    size = np.hypot(dr, dz)
    seg = np.c_[dz, -dr] / np.maximum(size, 1e-12)[:, None] * (size > 1e-9)[:, None]
    out = np.zeros((len(radius), 2))
    out[:-1] += seg
    out[1:] += seg
    return unit(out)


def lathe(base, axis, radius, reach, sides=16, u=(0.0, 1.0), v=None, inside=False):
    radius, reach = np.asarray(radius, float), np.asarray(reach, float)
    axis, side, rise = frame(axis)
    a = np.linspace(0, 2 * np.pi, sides + 1)
    spoke = np.cos(a)[:, None] * side + np.sin(a)[:, None] * rise
    p = np.asarray(base, float) + reach[:, None, None] * axis + radius[:, None, None] * spoke[None]
    slope = profile_normals(radius, reach) * (-1 if inside else 1)
    n = slope[:, None, :1] * spoke[None] + slope[:, None, 1:] * axis
    if v is None:
        run = np.r_[0, np.cumsum(np.hypot(np.diff(radius), np.diff(reach)))]
        v = run / max(run[-1], 1e-9)
    uv = np.stack(np.broadcast_arrays(np.linspace(*u, sides + 1)[None], np.asarray(v, float)[:, None]), -1)
    return wound(p.reshape(-1, 3), uv.reshape(-1, 2), unit(n.reshape(-1, 3)), lattice(len(radius), sides + 1))


def dish(centre, axis, radius, bulge, sides=32, rings=4):
    axis, side, rise = frame(axis)
    r = np.linspace(0, radius, rings + 1)[1:]
    a = np.linspace(0, 2 * np.pi, sides, endpoint=False)
    flat = (r[:, None] * np.cos(a)[None]).ravel(), (r[:, None] * np.sin(a)[None]).ravel()
    x, y = np.r_[0, flat[0]], np.r_[0, flat[1]]
    curve = (radius**2 + bulge**2) / (2 * bulge)
    lift = np.sqrt(curve**2 - x**2 - y**2) - (curve - bulge)
    p = np.asarray(centre, float) + x[:, None] * side + y[:, None] * rise + lift[:, None] * axis
    n = unit(x[:, None] * side + y[:, None] * rise + (lift + curve - bulge)[:, None] * axis)
    uv = np.c_[0.5 + 0.5 * x / radius, 0.5 - 0.5 * y / radius]
    k = np.arange(sides)
    fan = np.c_[np.zeros(sides, int), 1 + k, 1 + (k + 1) % sides]
    ring = [np.c_[b + k, b + sides + k, b + sides + (k + 1) % sides] for b in 1 + sides * np.arange(rings - 1)]
    ring += [np.c_[b + k, b + sides + (k + 1) % sides, b + (k + 1) % sides] for b in 1 + sides * np.arange(rings - 1)]
    return wound(p, uv, n, np.concatenate([fan, *ring]))


def block(centre, axes, size, uv=PLAIN, spread=0.008):
    axes = [unit(a) for a in axes]
    points, normals, tris, uvs = [], [], [], []
    for c in range(3):
        a, b = axes[(c + 1) % 3] * size[(c + 1) % 3] / 2, axes[(c + 2) % 3] * size[(c + 2) % 3] / 2
        for sign in (1, -1):
            q = np.asarray(centre, float) + axes[c] * size[c] / 2 * sign + np.array([-a - b, a - b, a + b, -a + b])
            tris.append(np.array([[0, 1, 2], [0, 2, 3]]) + 4 * len(points))
            points.append(q)
            normals.append(np.tile(axes[c] * sign, (4, 1)))
            uvs.append(np.asarray(uv) + spread * np.array([[0, 1], [1, 1], [1, 0], [0, 0]]))
    return wound(np.concatenate(points), np.concatenate(uvs), np.concatenate(normals), np.concatenate(tris))


def section(steps=4):
    out = [KNOTS[0]]
    for a, b in pairwise(KNOTS):
        f = np.linspace(0, 1, steps + 1)[1:] if a[1] != b[1] else np.ones(1)
        out += list(np.c_[a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f * f * (3 - 2 * f)])
    return np.array(out)


def across(drop):
    fine = section(16)
    run = np.r_[0, np.cumsum(np.hypot(*np.diff(fine, axis=0).T))]
    return np.interp(drop, fine[:, 0], run / run[-1])


def skin(path, facing, shape, u, back=False):
    slope = np.gradient(shape, axis=0)
    lean = unit(np.c_[slope[:, 0], slope[:, 1]])
    p = path[:, None] + UP * (BEAM_TOP - shape[None, :, :1]) + facing[:, None] * shape[None, :, 1:]
    n = facing[:, None] * lean[None, :, :1] + UP * lean[None, :, 1:]
    v = BEAM_BAND[0] + (BEAM_BAND[1] - BEAM_BAND[0]) * across(shape[:, 0])
    uv = np.stack(np.broadcast_arrays(np.asarray(u)[:, None], v[None]), -1)
    n = unit(n.reshape(-1, 3)) * (-1 if back else 1)
    return wound(p.reshape(-1, 3), uv.reshape(-1, 2), n, lattice(*p.shape[:2]))


def beam(path, facing, u):
    return join([skin(path, facing, section(4), u), skin(path - facing * SHEET, facing, section(2), u, back=True)])


def terminal(tip, way, facing, u, sign, turn=0.16, steps=8):
    a = np.linspace(0, np.pi, steps + 1)
    path = tip + way * turn * np.sin(a)[:, None] - facing * turn * (1 - np.cos(a))[:, None]
    normal = facing * np.cos(a)[:, None] + way * np.sin(a)[:, None]
    return beam(path, normal, u + sign * a * (turn + BEAM_DEEP / 2) / SPLICE)


def rail_post(foot, back, variant=0, base=0.0, sides=16, bury=0.9):
    centre = foot - back * POST_BACK
    r = POST_RADIUS
    radius, reach = [r, r, r, r * 0.8, 0.0], [-bury, base, POST_TOP - 0.014, POST_TOP + 0.002, POST_TOP + 0.008]
    v = [POST_BAND[1] + 0.03, POST_BAND[1], POST_BAND[0] + 0.01, POST_BAND[0], POST_BAND[0] - 0.02]
    stem = lathe(centre, UP, radius, reach, sides, u=(variant % 4 / 4, variant % 4 / 4 + 0.25), v=v)
    level = BEAM_TOP - BEAM_HIGH / 2
    deep = POST_BACK - r * 0.8 + VALLEY
    link = block(centre + back * (r * 0.8 + deep / 2) + UP * level, (back, UP, np.cross(back, UP)), (deep, 0.1, 0.07))
    bolt = lathe(foot + back * VALLEY + UP * level, back, [0.018, 0.016, 0.0], [0.0, 0.01, 0.014], 6, u=(PLAIN[0], PLAIN[0] + 0.02), v=np.full(3, PLAIN[1]))
    return join([stem, link, bolt])


def post_places(length, spacing, ends):
    first = END_POST if ends[0] else spacing / 2
    at = list(np.arange(first, length - 0.2, spacing))
    if not at:
        return np.array([length / 2]), length / 2
    if ends[1] and length - at[-1] > 0.9:
        at.append(length - END_POST)
    return np.array(at), first


def rail(path, facing, spacing=2.0, ends=(True, True), rows=150, base=None):
    path, facing = np.asarray(path, float), unit(facing)
    along = np.r_[0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
    at, first = post_places(along[-1], spacing, ends)
    u = (along - first) / SPLICE
    cuts = np.unique(np.r_[np.arange(0, len(path) - 1, rows), len(path) - 1])
    beams = [beam(path[a : b + 1], facing[a : b + 1], u[a : b + 1]) for a, b in pairwise(cuts)]
    for wanted, k, sign in zip(ends, (0, -1), (-1, 1)):
        if wanted:
            beams.append(terminal(path[k], unit(path[k] - path[k - sign]), facing[k], u[k], sign))
    posts = []
    for i, d in enumerate(at):
        foot = np.array([np.interp(d, along, path[:, j]) for j in range(3)])
        back = unit([np.interp(d, along, facing[:, j]) for j in range(3)])
        posts.append(rail_post(foot, back, i, 0.0 if base is None else float(np.interp(d, along, base))))
    return {"rail": beams, "rail_post": posts}


def steel_v(high):
    return 0.97 - 0.94 * np.clip(np.asarray(high, float) / STEEL_HIGH, -0.02, 1)


def rod(a, b, radius, sides=6, ground=None):
    a, b = np.asarray(a, float), np.asarray(b, float)
    long = np.linalg.norm(b - a)
    part = lathe(a, b - a, [radius, radius], [0.0, long], sides, u=(0.0, 0.3), v=[0.0, long])
    if ground is None:
        return part[0], np.c_[part[1][:, 0] + part[1][:, 1] * 0.7, np.full(len(part[0]), 0.3)], part[2], part[3]
    return part[0], np.c_[part[1][:, 0] * 3, steel_v(part[0][:, 1] - ground)], part[2], part[3]


def panel(a, b, low, high, shift=0.0):
    normal = np.cross(unit((b - a) * [1, 0, 1]), UP)
    c = np.array([a + UP * low, b + UP * low, b + UP * high, a + UP * high]) + shift
    wide = np.linalg.norm(b - a)
    uv = np.array([[0, -low], [wide, -low], [wide, -high], [0, -high]])
    t = np.array([[0, 1, 2], [0, 2, 3]])
    return join([wound(c, uv, np.tile(normal, (4, 1)), t), wound(c, uv, np.tile(-normal, (4, 1)), t.copy())])


def spread(path, spacing):
    along = np.r_[0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
    at = np.linspace(0, along[-1], max(round(along[-1] / spacing), 1) + 1)
    return np.stack([np.interp(at, along, path[:, j]) for j in range(3)], 1)


def hood(head, axis, radius, reach=0.2, lap=0.3, steps=24):
    axis, side, rise = frame(axis)
    a = np.linspace(-lap, np.pi + lap, steps + 1)
    out = np.cos(a)[:, None] * side + np.sin(a)[:, None] * rise
    front = reach * np.clip(np.sin((a + lap) / (np.pi + 2 * lap) * np.pi), 0, 1)[:, None] ** 0.6 * axis
    rim = head + out * radius
    p = np.concatenate([rim - axis * 0.02, rim + front, rim + front + out * 0.008])
    uv = np.concatenate([np.c_[a / 4, np.full(len(a), v)] for v in (0.1, 0.3, 0.32)])
    t = lattice(3, steps + 1)
    top = wound(p, uv, np.tile(out, (3, 1)), t)
    return join([top, wound(p, uv, np.tile(-out, (3, 1)), t.copy())])


def mirror_head(head, axis, radius=0.4, sides=32):
    axis = unit(axis)
    edge = radius + 0.03
    t = np.linspace(0, np.pi / 2, 6)[1:]
    rim_r = [radius - 0.004, radius + 0.004, edge - 0.006, edge, edge, *(edge * np.cos(t))]
    rim_z = [0.012, 0.022, 0.022, 0.014, -0.012, *(-0.012 - 0.1 * np.sin(t))]
    shell = lathe(head, axis, rim_r, rim_z, sides, u=(0.0, 2.0), inside=True)
    glass = dish(head + axis * 0.012, axis, radius, radius**2 / 6.0, sides)
    return {"orange": join([shell, hood(head, axis, edge + 0.002)]), "mirror": glass}


def mirror_mount(top, facing, apex, radius):
    axis, side, _ = frame(facing)
    bands = [lathe(top + UP * z, UP, [radius, radius + 0.007, radius + 0.007, radius], [-0.02, -0.02, 0.02, 0.02], 12) for z in (-0.1, 0.1)]
    plate = block(top + axis * (radius + 0.008), (side, UP, axis), (0.07, 0.3, 0.012))
    root = top + axis * (radius + 0.012)
    long = (apex - root) @ axis
    arm = lathe(root, axis, [0.05, 0.05, 0.024, 0.024, 0.06, 0.06], [0.0, 0.012, 0.012, long - 0.012, long - 0.012, long + 0.02], 10)
    return join([*bands, plate, arm])


def mirror_post(foot, high, radius=0.0445, sides=16, bury=0.8):
    r = [radius, radius, radius, radius * 0.75, 0.0]
    z = [-bury, 0.0, high, high + 0.016, high + 0.022]
    return lathe(foot, UP, r, z, sides, v=np.array(z) / 2.5)


def curve_mirror(foot, facing, centre=2.35, radius=0.4, reach=0.25, tilt=0.14):
    axis = unit(facing - UP * tilt)
    head = foot + UP * centre + unit(facing) * reach
    made = mirror_head(head, axis, radius)
    post = mirror_post(foot, centre + radius + 0.2)
    made["orange"] = join([post, made["orange"]])
    made["steel"] = mirror_mount(foot + UP * centre, unit(facing), head - axis * 0.112, 0.0445)
    return made


