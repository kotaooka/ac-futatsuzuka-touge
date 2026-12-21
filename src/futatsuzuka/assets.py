import hashlib
import json
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

API = "https://api.polyhaven.com/files/"
TEXTURES = (
    "asphalt_02", "leafy_grass", "forest_ground_04", "forest_leaves_04", "concrete_moss", "mossy_rock",
    "concrete_wall_006", "box_profile_metal_sheet",
)
MAPS = ("Diffuse", "nor_dx")
FONT = "https://raw.githubusercontent.com/google/fonts/main/ofl/zenmarugothic/"
FONTS = (("ZenMaruGothic-Bold.ttf", "ZenMaruGothic-Bold.ttf"), ("OFL.txt", "OFL-zenmarugothic.txt"))


def download(url):
    request = urllib.request.Request(url, headers={"User-Agent": "futatsuzuka-build/0.1"})
    with urllib.request.urlopen(request, timeout=60) as reply:
        return reply.read()


def fetch(url, path, md5=None, get=download):
    if path.exists():
        return path
    data = get(url)
    if md5 and hashlib.md5(data).hexdigest() != md5:
        raise OSError(f"受け取った素材が壊れています：{path.parent.name}/{path.name}")
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    part.write_bytes(data)
    part.replace(path)
    return path


def texture(name, folder, get):
    listing = json.loads(fetch(API + name, folder / name / "files.json", get=get).read_text(encoding="utf-8"))
    for key in MAPS:
        entry = listing[key]["2k"]["jpg"]
        fetch(entry["url"], folder / name / f"{key}.jpg", entry["md5"], get)


def fetch_all(cache, get=download):
    cache = Path(cache)
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(lambda name: texture(name, cache / "cc0", get), TEXTURES))
    for name, kept in FONTS:
        fetch(FONT + name, cache / "fonts" / kept, get=get)
