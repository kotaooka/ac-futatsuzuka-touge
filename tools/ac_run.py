import argparse
import json
import os
import shutil
import subprocess
import time
from pathlib import Path

GAME = Path(os.environ.get("AC_GAME", "C:/Program Files (x86)/Steam/steamapps/common/assettocorsa"))
HERE = Path(__file__).parent


def race_text(base, track, layout, car, skin, sun, weather):
    import configparser

    c = configparser.ConfigParser(interpolation=None, strict=False)
    c.optionxform = str
    c.read(base, encoding="utf-8-sig")
    r = c["RACE"]
    r["TRACK"], r["CONFIG_TRACK"], r["MODEL"], r["SKIN"], r["CARS"] = track, layout, car, skin, "1"
    c["CAR_0"]["SKIN"] = skin
    for k in [k for k in c["LIGHTING"] if k.startswith("__TRACK") or k in ("__CM_DATE", "__CM_WEATHER_TYPE", "__CM_WEATHER_CONTROLLER")]:
        del c["LIGHTING"][k]
    c["LIGHTING"].update({"SUN_ANGLE": str(sun), "TIME_MULT": "0", "__CM_DATE": "1785456000", "__CM_WEATHER_TYPE": str(weather)})
    c["LIGHTING"].update({"__TRACK_GEOTAG_LAT": "35.7576", "__TRACK_GEOTAG_LONG": "139.2535", "__TRACK_TIMEZONE_BASE_OFFSET": "32400"})
    if not c.has_section("WEATHER"):
        c.add_section("WEATHER")
    c["WEATHER"]["NAME"] = "sol_01_clear"
    if not c.has_section("SESSION_0"):
        c.add_section("SESSION_0")
    c["SESSION_0"].update({"TYPE": "1", "NAME": "Practice", "DURATION_MINUTES": "30", "SPAWN_SET": "START"})
    for k in ("REMOTE", "REPLAY", "BENCHMARK"):
        if c.has_section(k):
            c[k]["ACTIVE"] = "0"
    if not c.has_section("AUTOSPAWN"):
        c.add_section("AUTOSPAWN")
    c["AUTOSPAWN"]["ACTIVE"] = "1"
    from io import StringIO

    s = StringIO()
    c.write(s, space_around_delimiters=False)
    return s.getvalue()


def run(docs, track, layout, shots, out, car, skin, sun=-16, weather=15, delay=8, limit=100, settle=1.2, ideal=False, rays=()):
    running = subprocess.run(["tasklist", "/FI", "IMAGENAME eq acs.exe"], capture_output=True, check=True).stdout
    if b"acs.exe" in running:
        raise SystemExit("Assetto Corsa is already running. Nothing was started or changed")
    race = Path(docs) / "cfg" / "race.ini"
    saved = race.with_name("race.ini.before_test")
    keep = saved.read_bytes() if saved.exists() else race.read_bytes()
    saved.write_bytes(keep)
    assists = Path(docs) / "cfg" / "assists.ini"
    aids = assists.read_bytes() if ideal else None
    app = GAME / "apps" / "lua" / "futatsuzuka_dev"
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    try:
        app.mkdir(exist_ok=True)
        for f in (HERE / "ac_app").iterdir():
            shutil.copy(f, app / f.name)
        for f in [*app.glob("*.jpg"), app / "result.txt", app / "rays.txt"]:
            f.unlink(missing_ok=True)
        (app / "jobs.json").write_text(json.dumps({"delay": delay, "settle": settle, "quit": True, "shots": shots, **({"rays": rays} if rays else {})}))
        race.write_text(race_text(race, track, layout, car, skin, sun, weather), encoding="utf-8")
        if ideal:
            assists.write_bytes(aids.replace(b"IDEAL_LINE=0", b"IDEAL_LINE=1"))
        game = subprocess.Popen([str(GAME / "acs.exe")], cwd=GAME)
        end = time.time() + limit
        while game.poll() is None and time.time() < end:
            time.sleep(0.5)
        late = game.poll() is None
        if late:
            game.kill()
            game.wait()
        result = app / "result.txt"
        print(result.read_text() if result.exists() else "no result file", "| timed out" if late else "| closed by itself")
        for f in [*app.glob("*.jpg"), *app.glob("rays.txt")]:
            shutil.copy(f, out / f.name)
    finally:
        race.write_bytes(keep)
        saved.unlink(missing_ok=True)
        if ideal:
            assists.write_bytes(aids)
        if app.exists():
            shutil.rmtree(app)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("docs")
    p.add_argument("jobs")
    p.add_argument("out")
    p.add_argument("--track", default="ko_futatsuzuka_pass")
    p.add_argument("--layout", default="downhill")
    p.add_argument("--car", default="ks_toyota_ae86")
    p.add_argument("--skin", default="")
    p.add_argument("--limit", type=float, default=100)
    p.add_argument("--sun", type=float, default=-16)
    p.add_argument("--weather", type=int, default=15)
    p.add_argument("--ideal-line", action="store_true")
    a = p.parse_args()
    skin = a.skin or min(x.name for x in (GAME / "content/cars" / a.car / "skins").iterdir())
    run(a.docs, a.track, a.layout, json.loads(Path(a.jobs).read_text()), a.out, a.car, skin, sun=a.sun, weather=a.weather, limit=a.limit, ideal=a.ideal_line)
