import hashlib
import json

import pytest

from futatsuzuka import assets, looks


def site(damaged=False):
    asked = []

    def get(url):
        asked.append(url)
        if url.startswith(assets.API):
            name = url.removeprefix(assets.API)
            if name in assets.MODELS:
                def entry(path):
                    return {"url": f"https://x/{path}", "md5": hashlib.md5(f"https://x/{path}".encode()).hexdigest()}
                parts = [f"{name}.bin", *(f"textures/{name}_{p}_1k.jpg" for p in assets.MODELS[name])]
                return json.dumps({"gltf": {"1k": {"gltf": {**entry(f"{name}.gltf"), "include": {p: entry(p) for p in parts}}}}}).encode()
            return json.dumps({m: {"2k": {"jpg": {"url": f"https://x/{name}/{m}.jpg", "md5": hashlib.md5(f"https://x/{name}/{m}.jpg".encode()).hexdigest()}}} for m in assets.MAPS}).encode()
        return b"broken" if damaged and url.startswith("https://x/") else url.encode()

    return get, asked


def test_everything_is_fetched_once(tmp_path):
    get, asked = site()
    assets.fetch_all(tmp_path, get=get)
    for name in assets.TEXTURES:
        assert all((tmp_path / "cc0" / name / f"{m}.jpg").exists() for m in assets.MAPS)
    for family, files in assets.FONTS.items():
        assert all((tmp_path / "fonts" / name).exists() for name in (*files, f"OFL-{family}.txt"))
    for name in assets.MODELS:
        assert (tmp_path / "cc0" / name / f"{name}.gltf").exists() and (tmp_path / "cc0" / name / f"{name}.bin").exists()
    before = len(asked)
    assets.fetch_all(tmp_path, get=get)
    assert len(asked) == before


def test_a_damaged_file_is_not_kept(tmp_path):
    with pytest.raises(OSError, match="asphalt|leaves|grass|moss|rock|wall|ground|metal"):
        assets.fetch_all(tmp_path, get=site(damaged=True)[0])
    assert not list(tmp_path.rglob("*.jpg")) and not list(tmp_path.rglob("*.part"))


def test_the_list_covers_what_the_pictures_use():
    assert {row[0] for row in looks.DETAILS.values()} | {"asphalt_02", "concrete_wall_006", "box_profile_metal_sheet", "japanese_cedar_bark", "jolcham_oak_bark_01", "beige_wall_001", "red_brick_03", "concrete_wall_008", "corrugated_iron_02", "worn_mossy_plasterwall", "brick_pavement_04", "brushed_concrete_04", "green_metal_rust"} == set(assets.TEXTURES)
