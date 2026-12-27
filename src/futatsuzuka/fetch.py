import json
import os
import shutil
import urllib.error
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPException
from pathlib import Path

BASE = "https://gic-tokyo.s3.ap-northeast-1.amazonaws.com/2023/dig"
MAP = "https://api.openstreetmap.org/api/0.6/map.json?bbox=139.248,35.750,139.260,35.766"
AGENT = {"User-Agent": "futatsuzuka-build/0.1"}
TERMS = "https://gic-tokyo.s3.ap-northeast-1.amazonaws.com/2023/dig/doc/license.pdf"
SHEETS = (
    "09KC8668", "09KC8669", "09KC8678", "09KC8679", "09KC8688", "09KC8689",
    "09KC8698", "09KC8699", "09KC9608", "09KC9609", "09KC9618", "09KC9619",
)
ON_ROAD = ("09KC8678", "09KC8679", "09KC8688", "09KC8689", "09KC8698", "09KC9608")
MORE_MAP = "https://api.openstreetmap.org/api/0.6/map.json?bbox=139.232,35.742,139.256,35.765"
MORE_SHEETS = (
    "09KC8677", "09KC8686", "09KC8687", "09KC8696", "09KC8697", "09KC9605", "09KC9606",
    "09KC9607", "09KC9615", "09KC9616", "09KC9625", "09KC9626", "09KC9635", "09KC9636", "09KC9645",
)
MORE_ON_ROAD = (
    "09KC8677", "09KC8687", "09KC8697", "09KC9606", "09KC9607", "09KC9615", "09KC9616",
    "09KC9625", "09KC9626", "09KC9635", "09KC9636", "09KC9645",
)
ROUND_SHEETS = (
    "09KC9628", "09KC9629", "09KC9637", "09KC9638", "09KC9639", "09KC9646", "09KC9647",
    "09KC9648", "09KC9649", "09KC9658", "09KC9659", "09KC9720", "09KC9730", "09KC9740",
)
ROUND_ON_ROAD = ("09KC9618", "09KC9619", "09KC9629", "09KC9639", "09KC9646", "09KC9647", "09KC9648", "09KC9649")
PLAN = [(kind, sheet) for kind in ("grd25", "grd50", "ortho") for sheet in SHEETS + MORE_SHEETS + ROUND_SHEETS]
PLAN += [("lp", sheet) for sheet in ON_ROAD + MORE_ON_ROAD + ROUND_ON_ROAD]
LABELS = {
    "grd25": ("標高 0.25 m", 199),
    "grd50": ("標高 0.5 m", 51),
    "ortho": ("航空写真", 262),
    "lp": ("点群 LAS", 5548),
}


class Incomplete(RuntimeError):
    def __init__(self, items):
        self.items = list(items)
        super().__init__("足りない図郭：" + "、".join(f"{kind}/{sheet}" for kind, sheet in self.items))


def place(cache, kind, sheet):
    return Path(cache) / kind / f"{sheet}.zip"


def missing(cache, plan=PLAN):
    return [item for item in plan if not place(cache, *item).exists()]


def require(cache, plan=PLAN):
    if lost := missing(cache, plan):
        raise Incomplete(lost)


def save(url, target, check, timeout=60):
    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_name(target.name + ".part")
    try:
        with urllib.request.urlopen(urllib.request.Request(url, headers=AGENT), timeout=timeout) as reply:
            size = reply.headers.get("Content-Length")
            with open(part, "wb") as file:
                shutil.copyfileobj(reply, file, 1 << 20)
        if size is not None and part.stat().st_size != int(size):
            raise OSError(f"{part.stat().st_size} of {size} bytes")
        if not check(part):
            raise OSError("the file is broken")
        part.replace(target)
    finally:
        part.unlink(missing_ok=True)


def store(path, write):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(f"{path.name}.{os.getpid()}.part")
    try:
        with open(part, "wb") as file:
            write(file)
        part.replace(path)
    finally:
        part.unlink(missing_ok=True)


def whole_zip(path):
    try:
        with zipfile.ZipFile(path) as z:
            return z.testzip() is None
    except zipfile.BadZipFile:
        return False


def whole_map(path):
    try:
        return bool(json.loads(path.read_text(encoding="utf-8"))["elements"])
    except (ValueError, KeyError):
        return False


def fetch(cache, plan=PLAN, base=BASE, workers=3):
    def one(item):
        try:
            save(f"{base}/{item[0]}/{item[1]}.zip", place(cache, *item), whole_zip)
        except (OSError, HTTPException) as error:
            print(f"{item[0]}/{item[1]}: {error}")
            return
        print(f"{item[0]}/{item[1]}")

    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(one, missing(cache, plan)))
    require(cache, plan)


def listing(items):
    lines = []
    for kind, (label, size) in LABELS.items():
        sheets = [s for k, s in items if k == kind]
        if sheets:
            whole = sum(k == kind for k, _ in PLAN)
            lines.append(f"{label}（{kind}）：{len(sheets)} ファイル、約 {size * len(sheets) / whole:.0f} MB\n  {' '.join(sheets)}")
    return "\n".join(lines)


def run(cache, agree, base=BASE, plan=PLAN):
    items = missing(cache, plan)
    if not items:
        print("図郭はすべてそろっています")
        return True
    print(listing(items))
    if not agree:
        print(f"取得するには、規約（{TERMS}）を読み、同意したうえで --agree を付ける")
        return False
    fetch(cache, plan, base)
    return True


def fetch_map(cache):
    for name, url in (("osm.json", MAP), ("osm_akigawa.json", MORE_MAP)):
        target = Path(cache) / name
        if not target.exists():
            save(url, target, whole_map)
