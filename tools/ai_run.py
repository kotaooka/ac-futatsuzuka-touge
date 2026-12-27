import configparser
import json
import os
import shutil
import subprocess
import sys
import time
from io import StringIO
from pathlib import Path

GAME = Path(os.environ["AC_GAME"])
DOCS = Path(os.environ["AC_DOCS"])
HERE = Path(__file__).parent
track, layout, models, cars, seconds, out = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), float(sys.argv[5]), sys.argv[6]
laps = sys.argv[7] if len(sys.argv) > 7 else "1"
if b"acs.exe" in subprocess.run(["tasklist"], capture_output=True, check=True).stdout:
    raise SystemExit("RUNNING")
slots = int(json.loads((GAME / "content/tracks" / track / "ui" / layout / "ui_track.json").read_text(encoding="utf-8"))["pitboxes"])
if cars > slots:
    raise SystemExit(f"{cars} cars, {slots} pit boxes")
models = models.split(",")
skins = {m: sorted(x.name for x in (GAME / "content/cars" / m / "skins").iterdir()) for m in models}
race = DOCS / "cfg" / "race.ini"
keep = race.read_bytes()
c = configparser.ConfigParser(interpolation=None, strict=False)
c.optionxform = str
c.read(race, encoding="utf-8-sig")
for name in [n for n in c.sections() if n.startswith(("CAR_", "SESSION_"))]:
    c.remove_section(name)
r = c["RACE"]
r.update({"TRACK": track, "CONFIG_TRACK": layout, "MODEL": models[0], "SKIN": skins[models[0]][0], "CARS": str(cars), "AI_LEVEL": "100", "RACE_LAPS": laps, "PENALTIES": "0"})
for k in ("REMOTE", "REPLAY", "BENCHMARK"):
    if c.has_section(k):
        c[k]["ACTIVE"] = "0"
c["WEATHER"]["NAME"] = "sol_01_clear"
c["LIGHTING"].update({"SUN_ANGLE": "-16", "TIME_MULT": "0", "__CM_WEATHER_TYPE": "15"})
c.add_section("SESSION_0")
c["SESSION_0"].update({"NAME": "Quick Race", "DURATION_MINUTES": "0", "SPAWN_SET": "START", "TYPE": "3", "LAPS": laps, "STARTING_POSITION": str(cars)})
for i in range(cars):
    c.add_section(f"CAR_{i}")
    car = models[i % len(models)]
    c[f"CAR_{i}"].update({"MODEL": "-" if i == 0 else car, "SKIN": skins[car][i % len(skins[car])], "SETUP": "", "MODEL_CONFIG": "", "BALLAST": "0", "RESTRICTOR": "0", "DRIVER_NAME": f"car{i}", "NATION_CODE": "JPN", "NATIONALITY": "Japan"})
    if i:
        c[f"CAR_{i}"].update({"AI_LEVEL": "100", "AI_AGGRESSION": "0"})
if not c.has_section("AUTOSPAWN"):
    c.add_section("AUTOSPAWN")
c["AUTOSPAWN"]["ACTIVE"] = "1"
s = StringIO()
c.write(s, space_around_delimiters=False)
app = GAME / "apps" / "lua" / "futatsuzuka_ai"
try:
    app.mkdir(exist_ok=True)
    for f in (HERE / "ai_app").iterdir():
        shutil.copy(f, app / f.name)
    (app / "jobs.json").write_text(json.dumps({"seconds": seconds}))
    race.write_text(s.getvalue(), encoding="utf-8")
    game = subprocess.Popen([str(GAME / "acs.exe")], cwd=GAME)
    end = time.time() + seconds + 120
    while game.poll() is None and time.time() < end:
        time.sleep(0.5)
    if game.poll() is None:
        game.kill()
        game.wait()
        print("timed out")
    log = app / "log.csv"
    if log.exists():
        shutil.copy(log, out)
        print("log", log.stat().st_size)
    else:
        print("no log")
finally:
    race.write_bytes(keep)
    if app.exists():
        shutil.rmtree(app)
