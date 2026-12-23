import json
import re
import zipfile
from pathlib import Path

from .track import LAYOUTS, ROOT, TRACK_ID, version

PAPERS = ("README.md", "README.ja.md", "LICENSE")
PAGE = "https://github.com/kotaooka/ac-futatsuzuka-touge/blob/main/"
PICTURE = "https://raw.githubusercontent.com/kotaooka/ac-futatsuzuka-touge/main/"
DATA = ("ai_hints.ini", "cameras.ini", "cameras_1.ini", "crew.ini", "groove.ini", "ideal_line.ai", "lighting.ini", "map.ini", "surfaces.ini")


def needed():
    out = [f"{TRACK_ID}_ground.kn5", "extension/ext_config.ini"]
    for name in LAYOUTS:
        out += [f"{TRACK_ID}_{name}.kn5", f"models_{name}.ini", f"models_{name}.vao-patch", f"{name}/map.png", f"{name}/ai/fast_lane.ai"]
        out += [f"{name}/data/{file}" for file in DATA] + [f"ui/{name}/{file}" for file in ("outline.png", "preview.png", "ui_track.json")]
    return out


def readme(path):
    def moved(match):
        target = match["target"]
        if target.startswith(("https://", "#")) or target in PAPERS:
            return match[0]
        return match["before"] + (PICTURE if target.endswith((".jpg", ".png")) else PAGE) + target + match["after"]

    return re.sub(r'(?P<before>\]\(|src=")(?P<target>[^)"]+)(?P<after>\)|")', moved, Path(path).read_text(encoding="utf-8"))


def checked(folder):
    have, want = {path.relative_to(folder).as_posix() for path in folder.rglob("*") if path.is_file()}, set(needed())
    if want - have:
        raise FileNotFoundError(f"The built track lacks: {', '.join(sorted(want - have))}")
    if have - want:
        raise ValueError(f"The built track has files that do not belong to it: {', '.join(sorted(have - want))}")
    for name in LAYOUTS:
        made = json.loads((folder / "ui" / name / "ui_track.json").read_text(encoding="utf-8"))["version"]
        if made != version():
            raise ValueError(f"The track was built as version {made}, but this is {version()}. Build it again")
    return sorted(want)


def pack(folder, out):
    folder, out = Path(folder), Path(out)
    files = checked(folder)
    out.mkdir(parents=True, exist_ok=True)
    made = out / f"{TRACK_ID}-{version()}.zip"
    part = made.with_suffix(".part")
    try:
        with zipfile.ZipFile(part, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
            for name in files:
                archive.write(folder / name, f"content/tracks/{TRACK_ID}/{name}")
            for name in PAPERS:
                archive.writestr(zipfile.ZipInfo.from_file(ROOT / name, name), readme(ROOT / name) if name.endswith(".md") else (ROOT / name).read_bytes(), zipfile.ZIP_DEFLATED)
        part.replace(made)
    finally:
        part.unlink(missing_ok=True)
    return made
