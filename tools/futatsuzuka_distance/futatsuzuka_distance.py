import os

import ac
import acsys

TRACK = "ko_futatsuzuka_pass"
points = []
left_sign = 1.0
label = None
detail = None
last = -1
clock = 0.0
since_full = 9.0


def load():
    global left_sign
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "centre.txt")
    with open(path) as source:
        left_sign = float(source.readline())
        for line in source:
            x, z, s = line.split()
            points.append((float(x), float(z), float(s)))


def acMain(version):
    global label, detail
    app = ac.newApp("Futatsuzuka Distance")
    ac.setSize(app, 250, 96)
    label = ac.addLabel(app, "-")
    ac.setPosition(label, 12, 28)
    ac.setFontSize(label, 34)
    detail = ac.addLabel(app, "")
    ac.setPosition(detail, 14, 72)
    ac.setFontSize(detail, 15)
    try:
        if ac.getTrackName(0) == TRACK:
            load()
    except (OSError, ValueError) as error:
        ac.log("futatsuzuka_distance: " + str(error))
    return "Futatsuzuka Distance"


def nearest(x, z, indices):
    best, where = 1e18, 0
    for i in indices:
        px, pz, _ = points[i]
        d = (px - x) * (px - x) + (pz - z) * (pz - z)
        if d < best:
            best, where = d, i
    return where, best


def acUpdate(dt):
    global last, clock, since_full
    clock += dt
    since_full += dt
    if clock < 0.1 or not points:
        return
    clock = 0.0
    x, _, z = ac.getCarState(0, acsys.CS.WorldPosition)
    count = len(points)
    if last < 0 or since_full > 2.0:
        last, gap = nearest(x, z, range(0, count, 4))
        since_full = 0.0
    last, gap = nearest(x, z, range(max(last - 60, 0), min(last + 61, count)))
    a = points[max(last - 1, 0)]
    b = points[min(last + 1, count - 1)]
    px, pz, s = points[last]
    cross = (b[0] - a[0]) * (z - pz) - (b[1] - a[1]) * (x - px)
    side = "L" if cross * left_sign > 0 else "R"
    ac.setText(label, str(round(s)) + " m")
    ac.setText(detail, side + " " + str(round(gap**0.5, 1)) + " m from centre")
