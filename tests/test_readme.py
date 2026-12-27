import csv
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PAGES = ("README.md", "README.ja.md", "docs/overtake.md")
SOURCES = ("CC BY 4.0", "tokyopc-tama-2023", "openstreetmap.org/copyright", "ODbL", "maps.gsi.go.jp/development/ichiran.html", "polyhaven.com", "ambientcg.com", "Zen Maru Gothic", "Zen Kaku Gothic New", "M PLUS 1p", "Mochiy Pop One", "Yuji Boku", "Archivo Narrow", "Open Font License 1.1")


@pytest.mark.parametrize("page", PAGES)
def test_every_source_is_credited(page):
    text = (ROOT / page).read_text(encoding="utf-8")
    assert [name for name in SOURCES if name not in text] == []


@pytest.mark.parametrize("page", PAGES)
def test_every_picture_and_file_in_the_page_is_there(page):
    text = (ROOT / page).read_text(encoding="utf-8")
    links = re.findall(r'\]\(([^)#]+)\)|src="([^"]+)"', text)
    local = [a or b for a, b in links if not (a or b).startswith("http")]
    assert local
    assert [name for name in local if not ((ROOT / page).parent / name).exists()] == []


@pytest.mark.parametrize("page", PAGES[:2])
def test_the_number_of_recorded_objects_is_the_number_in_the_tables(page):
    sure = [row["certainty"] == "確認" for name in ("roadside.csv", "structures.csv") for path in sorted((ROOT / "data").rglob(name)) for row in csv.DictReader(path.open(encoding="utf-8"))]
    text = (ROOT / page).read_text(encoding="utf-8")
    for count in (len(sure), sum(sure), len(sure) - sum(sure)):
        assert f"{count:,}" in text
