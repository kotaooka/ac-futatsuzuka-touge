from PIL import Image

from futatsuzuka import build


def test_the_ground_picture_is_made_again_when_a_sheet_is_added(tmp_path, monkeypatch):
    (tmp_path / "ortho").mkdir()
    (tmp_path / "tiles").mkdir()
    made = []

    def pictures(_photo, area):
        made.append(area)
        return {"land_0_0": Image.new("RGB", (16, 16), (len(made), 0, 0))}

    monkeypatch.setattr(build.survey, "Photo", lambda _folder: None)
    monkeypatch.setattr(build.land, "pictures", pictures)
    for name, count in (("a.zip", 1), ("a.zip", 1), ("b.zip", 2)):
        (tmp_path / "ortho" / name).write_bytes(b"")
        build.aerial(tmp_path)
        assert len(made) == count
