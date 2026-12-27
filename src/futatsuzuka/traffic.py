import re

import numpy as np

EDGE = 0.06
GREEN = {"k": 18.0}
LONG, YELLOW, TURN, CROSS = 30.0, 3.0, 5.5, 12.0
CLEAR = 1.5
BLINK = 5.0
SHIFT = {"t": 0.0, "k": 14.0, "a": 6.0, "b": 34.0}
ARROWS = ("k",)
LENS = re.compile(r"signal_(green|yellow|red|arrow_up|arrow_right)(?:_(?:on|off|flash|lit))?$")
PICTURE = {"green": "signal_green_on", "yellow": "signal_yellow_on", "red": "signal_red_on", "arrow_up": "signal_arrow_up", "arrow_right": "signal_arrow_right", "stop": "walk_stop", "go": "walk_go"}
FIRST = {"m": ("green", "go"), "s": ("red", "stop")}
GLOW = {"green": "70,255,190", "yellow": "255,170,40", "red": "255,46,34", "arrow_up": "70,255,190", "arrow_right": "70,255,190", "stop": "255,60,46", "go": "80,255,190"}
LAMPS = {"m": ("green", "yellow", "red", "arrow_up", "arrow_right", "go", "stop"), "s": ("green", "yellow", "red", "go", "stop")}


def blinking(start, end):
    return [(at, at + 0.25) for at in np.arange(start, end - 0.01, 0.5)]


def timing(plan):
    green = GREEN.get(plan, LONG)
    yellow = green + YELLOW
    arrow = yellow + (TURN if plan in ARROWS else 0.0)
    clear = arrow + CLEAR
    cross = clear + CROSS
    return green, yellow, arrow, clear, cross, cross + YELLOW, cross + YELLOW + CLEAR


def spans(plan, road, name):
    green, yellow, arrow, clear, cross, late, long = timing(plan)
    if road == "m":
        plans = {"green": [(0, green)], "yellow": [(green, yellow)], "red": [(yellow, long)], "arrow_up": [(yellow, arrow)], "arrow_right": [(yellow, arrow)], "go": [(0, green - BLINK - 2), *blinking(green - BLINK - 2, green - 2)], "stop": [(green - 2, long)]}
    else:
        plans = {"green": [(clear, cross)], "yellow": [(cross, late)], "red": [(0, clear), (late, long)], "go": [(clear, cross - BLINK - 1), *blinking(cross - BLINK - 1, cross - 1)], "stop": [(0, clear), (cross - 1, long)]}
    return plans[name]


def split(style):
    words = style.split("+")
    plan = next((word.removeprefix("plan_") for word in words if word.startswith("plan_")), None)
    return "+".join(word for word in words if not word.startswith("plan_")), plan


def halved(part, top):
    points, uv, normals, triangles = part
    low, high = points[:, 1].min(), points[:, 1].max()
    middle = (low + high) / 2
    points, uv = points.copy(), uv.copy()
    lower = points[:, 1] < middle
    points[lower if top else ~lower, 1] = middle
    uv[lower if top else ~lower, 1] = 0.5
    return points, uv, normals, triangles


def wired(made, plan, style):
    if plan is None:
        return made
    road = "m" if style.startswith("go") else "s"
    out = {}
    for name, parts in made.items():
        if found := LENS.match(name):
            out.setdefault(f"signal_{plan}_{road}_{found[1]}", []).extend(parts)
        elif name.startswith("walk_"):
            for lamp, top in (("stop", True), ("go", False)):
                out.setdefault(f"signal_{plan}_{road}_{lamp}", []).extend(halved(part, top) for part in parts)
        else:
            out.setdefault(name, []).extend(parts)
    return out


def lamps():
    return [(plan, road, lamp) for plan in SHIFT for road in LAMPS for lamp in LAMPS[road] if (plan in ARROWS or not lamp.startswith("arrow"))]


def lamp(name):
    found = re.match(rf"signal_([{''.join(SHIFT)}])_([ms])_(\w+)$", name)
    return found.groups() if found else None


def cycle(plan):
    return timing(plan)[-1]


def lit(plan, road, name, at):
    phase = (at - SHIFT[plan]) % cycle(plan)
    return any(start <= phase < end for start, end in spans(plan, road, name))


def curve(plan, road, name):
    long = cycle(plan)
    edges = sorted({(edge + SHIFT[plan]) % long for span in spans(plan, road, name) for edge in span})
    knots = [(0.0, lit(plan, road, name, 0.0))]
    for edge in edges:
        before, after = lit(plan, road, name, edge - 0.01), lit(plan, road, name, edge + 0.01)
        if before != after and EDGE < edge < long - EDGE:
            knots += [(edge - EDGE / 2, before), (edge + EDGE / 2, after)]
    knots.append((long, knots[-1][1]))
    return "(|" + "|".join(f"{at / long:.5f}={int(on)}" for at, on in knots) + "|)"


def config():
    out = []
    for k, (plan, road, name) in enumerate(lamps()):
        tag = f"{plan}_{road}_{name}".upper()
        flash = f"FLASHING_FREQUENCY={1 / cycle(plan):.7f}\nFLASHING_SMOOTHNESS=LINEAR\nFLASHING_SKIP_OFF_STATE=0\nFLASHING_SKIP_DOWNHILL_STATE=1\nFLASHING_NOISE_AMPLITUDE=0\nFLASHING_MIN_VALUE=0\nFLASHING_SYNCED=1\nFLASHING_LUT={curve(plan, road, name)}\n"
        when = "INPUT=SUN\nLUT=(|0=1|86=1|88=0|180=0|)" if plan == "t" else "INPUT=ONE"
        out.append(f"[CONDITION_{200 + 2 * k}]\nNAME=FUTATSUZUKA_{tag}\n{when}\n{flash}")
        out.append(f"""[MATERIAL_ADJUSTMENT_{200 + 2 * k}]
ACTIVE=1
DESCRIPTION=signal {tag.lower()} by day
MATERIALS=signal_{plan}_{road}_{name}
KEY_0=ksAmbient
VALUE_0=1.1
VALUE_0_OFF=0.03
KEY_1=ksDiffuse
VALUE_1=0.3
VALUE_1_OFF=0.03
CONDITION=FUTATSUZUKA_{tag}
""")
        if plan == "t":
            continue
        out.append(f"[CONDITION_{201 + 2 * k}]\nNAME=FUTATSUZUKA_{tag}_NIGHT\nINPUT=SUN\nLUT=(|0=0|86=0|88=1|180=1|)\n{flash}")
        out.append(f"""[MATERIAL_ADJUSTMENT_{201 + 2 * k}]
ACTIVE=1
DESCRIPTION=signal {tag.lower()} at night
MATERIALS=signal_{plan}_{road}_{name}
KEY_0=ksEmissive
VALUE_0={GLOW[name]},0.02
VALUE_0_OFF=0,0,0
CONDITION=FUTATSUZUKA_{tag}_NIGHT
""")
        if name in ("green", "red"):
            out.append(f"""[LIGHT_SERIES_{200 + k}]
ACTIVE=1
DESCRIPTION=glow of signal {tag.lower()}
MATERIALS=signal_{plan}_{road}_{name}
DIRECTION=0,-1,0
SPOT=360
RANGE=9
RANGE_GRADIENT_OFFSET=0.2
FADE_AT=150
FADE_SMOOTH=30
CLUSTER_THRESHOLD=0.5
COLOR={GLOW[name]},0.004
SINGLE_FREQUENCY=0
CONDITION=FUTATSUZUKA_{tag}_NIGHT
""")
    return "\n".join(out)
