import hashlib
import json
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

API = "https://api.polyhaven.com/files/"
TEXTURES = (
    "asphalt_02", "leafy_grass", "forest_ground_04", "forest_leaves_04", "concrete_moss", "mossy_rock",
    "concrete_wall_006", "box_profile_metal_sheet", "japanese_cedar_bark", "jolcham_oak_bark_01",
    "beige_wall_001", "red_brick_03", "concrete_wall_008", "corrugated_iron_02", "worn_mossy_plasterwall",
    "brick_pavement_04", "brushed_concrete_04", "green_metal_rust",
)
MODELS = {"modular_electricity_poles": ("pieces_diff",), "modular_chainlink_fence": ("wire_diff", "posts_diff"), "covered_car": ("diff",)}
MAPS = ("Diffuse", "nor_dx")
FONT = "https://raw.githubusercontent.com/google/fonts/main/ofl/"
FONTS = {
    "zenmarugothic": ("ZenMaruGothic-Bold.ttf",), "zenkakugothicnew": ("ZenKakuGothicNew-Medium.ttf", "ZenKakuGothicNew-Bold.ttf"), "mplus1p": ("MPLUS1p-Black.ttf",), "mplusrounded1c": ("MPLUSRounded1c-Regular.ttf",),
    "mochiypopone": ("MochiyPopOne-Regular.ttf",), "yujiboku": ("YujiBoku-Regular.ttf",), "archivonarrow": ("ArchivoNarrow[wght].ttf",),
}
TERMS = {"mplusrounded1c": "METADATA.pb"}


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


def model(name, folder, get):
    listing = json.loads(fetch(API + name, folder / name / "files.json", get=get).read_text(encoding="utf-8"))
    main = listing["gltf"]["1k"]["gltf"]
    wanted = {f"{name}.bin", *(f"textures/{name}_{part}_1k.jpg" for part in MODELS[name])}
    for path in sorted(wanted):
        entry = main["include"][path]
        fetch(entry["url"], folder / name / path, entry["md5"], get)
    fetch(main["url"], folder / name / f"{name}.gltf", main["md5"], get)


def fetch_all(cache, get=download):
    cache = Path(cache)
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(lambda name: texture(name, cache / "cc0", get), TEXTURES))
        list(pool.map(lambda name: model(name, cache / "cc0", get), MODELS))
    for family, files in FONTS.items():
        for name in files:
            fetch(FONT + f"{family}/{urllib.parse.quote(name)}", cache / "fonts" / name, get=get)
        fetch(FONT + f"{family}/{TERMS.get(family, 'OFL.txt')}", cache / "fonts" / f"OFL-{family}.txt", get=get)
