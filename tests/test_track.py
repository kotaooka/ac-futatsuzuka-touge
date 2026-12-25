import numpy as np
import pytest

from futatsuzuka import track


def test_installing_forgets_only_the_old_lines_of_this_track(tmp_path, monkeypatch):
    monkeypatch.setattr(track, "game_running", lambda: False)
    game, source = tmp_path / "game", tmp_path / "made"
    (game / "content" / "tracks").mkdir(parents=True)
    source.mkdir()
    (source / "a.kn5").write_bytes(b"x")
    kept = game / "cache" / "ai_payloads" / "monza_.bin"
    old = [game / "cache" / folder / f"{track.TRACK_ID}_downhill_1.bin" for folder in ("ai_alt_lanes", "ai_grids", "ai_payloads")]
    for path in (kept, *old):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"x")
    assert (track.install(source, game) / "a.kn5").exists()
    assert kept.exists() and not any(path.exists() for path in old)


def test_the_version_comes_from_one_place():
    import tomllib
    from pathlib import Path

    root = Path(track.__file__).resolve().parents[2]
    assert track.version() == tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))["project"]["version"]


def test_the_picture_in_the_track_list_is_the_photograph_when_there_is_one(tmp_path, monkeypatch):
    from PIL import Image

    monkeypatch.setattr(track, "PREVIEWS", tmp_path)
    assert track.preview("uphill").size == (355, 200)
    Image.new("RGB", (710, 400), (200, 10, 10)).save(tmp_path / "preview_uphill.png")
    shown = track.preview("uphill")
    assert shown.size == (355, 200) and shown.getpixel((100, 100)) == (200, 10, 10)


def test_both_credits_name_every_source_of_data():
    for text in (track.CREDITS, track.CREDITS_ENGLISH):
        assert all(word in text for word in ("CC BY 4.0", "OpenStreetMap", "ODbL", "maps.gsi.go.jp"))


def test_a_task_list_in_another_character_set_does_not_stop_the_check(monkeypatch):
    from types import SimpleNamespace

    monkeypatch.setattr(track.sys, "platform", "win32")
    for listing, answer in ((b"acs.exe  123 Console", True), ("情報: 該当なし".encode("cp932"), False)):
        monkeypatch.setattr(track.subprocess, "run", lambda *a, listing=listing, **k: SimpleNamespace(stdout=None if k.get("text") else listing))
        assert track.game_running() is answer


def game_with_a_track(tmp_path, monkeypatch):
    monkeypatch.setattr(track, "game_running", lambda: False)
    game, source = tmp_path / "game", tmp_path / "made"
    old = game / "content" / "tracks" / track.TRACK_ID
    old.mkdir(parents=True)
    (old / "old.kn5").write_bytes(b"old")
    source.mkdir()
    (source / "new.kn5").write_bytes(b"new")
    return game, source, old


def test_a_copy_that_fails_leaves_the_old_track_as_it_was(tmp_path, monkeypatch):
    game, source, old = game_with_a_track(tmp_path, monkeypatch)

    def full(source, target):
        target.mkdir()
        (target / "new.kn5").write_bytes(b"n")
        raise OSError("no space left")

    monkeypatch.setattr(track.shutil, "copytree", full)
    with pytest.raises(OSError, match="no space"):
        track.install(source, game, replace=True)
    assert [p.name for p in old.parent.iterdir()] == [track.TRACK_ID]
    assert [p.name for p in old.iterdir()] == ["old.kn5"]


def test_an_old_track_that_cannot_be_moved_stays_in_place(tmp_path, monkeypatch):
    game, source, old = game_with_a_track(tmp_path, monkeypatch)
    rename = track.Path.rename

    def held(self, target):
        if self.name.endswith(".new"):
            raise PermissionError("in use")
        return rename(self, target)

    monkeypatch.setattr(track.Path, "rename", held)
    with pytest.raises(PermissionError):
        track.install(source, game, replace=True)
    assert [p.name for p in old.parent.iterdir()] == [track.TRACK_ID]
    assert [p.name for p in old.iterdir()] == ["old.kn5"]


def test_replacing_leaves_only_the_new_track(tmp_path, monkeypatch):
    game, source, old = game_with_a_track(tmp_path, monkeypatch)
    track.install(source, game, replace=True)
    assert [p.name for p in old.parent.iterdir()] == [track.TRACK_ID]
    assert [p.name for p in old.iterdir()] == ["new.kn5"]


def test_an_install_cut_off_between_the_two_moves_is_put_right_by_the_next_one(tmp_path, monkeypatch):
    game, source, old = game_with_a_track(tmp_path, monkeypatch)
    old.rename(old.with_name(f"{track.TRACK_ID}.old"))
    track.install(source, game, replace=True)
    assert [p.name for p in old.parent.iterdir()] == [track.TRACK_ID]
    assert [p.name for p in old.iterdir()] == ["new.kn5"]


def test_walls_are_not_listed_as_a_surface_to_drive_on():
    keys = [line.split("=")[1] for line in track.surfaces_text().splitlines() if line.startswith("KEY=")]
    assert "ROAD" in keys and "GROUND" in keys
    assert not [key for key in keys if "WALL" in key]


def test_the_shop_start_puts_the_cars_in_the_bays_and_times_only_the_pass():
    from pathlib import Path
    from types import SimpleNamespace

    import numpy as np

    from futatsuzuka import structures
    from futatsuzuka.mesh import inside_polygon

    shop, down = track.LAYOUTS["convenience_store"], track.LAYOUTS["downhill"]
    assert (shop["start"], shop["finish"], shop["sign"]) == (down["start"], down["finish"], down["sign"])
    ground = SimpleNamespace(sample=lambda x, y: np.full(len(x), 191.5))
    places = track.parked(shop, ground)
    assert len(places) == 17
    here = np.array([[p[0], -p[2]] for p, _ in places])
    assert here == pytest.approx(np.array(shop["spots"])[:, :2], abs=0.01)
    assert all(p[1] == pytest.approx(192.0) for p, _ in places)
    store = next(t for t in structures.load(Path(track.__file__).resolve().parents[2] / "data" / "akigawa" / "structures.csv") if t.kind == "store").points[:, :2]
    ahead = np.array([[way[0], -way[2]] for _, way in places])
    beside = np.c_[ahead[:, 1], -ahead[:, 0]]
    cars = [np.array([at + a * u + b * v for a in np.linspace(-2.2, 2.2, 23) for b in np.linspace(-0.9, 0.9, 10)]) for at, u, v in zip(here, ahead, beside)]
    corners = [np.array([at + a * u + b * v for a, b in ((-2.2, -0.9), (2.2, -0.9), (2.2, 0.9), (-2.2, 0.9))]) for at, u, v in zip(here, ahead, beside)]
    assert not any(inside_polygon(car, ring).any() for i, car in enumerate(cars) for k, ring in enumerate([store, *corners]) if k != i + 1)
    assert not any(inside_polygon(at[None] + u * d, ring).any() for at, u in zip(here, ahead) for d in (3.0, 5.0) for ring in corners)


def test_every_bay_gives_a_pit_and_a_start_for_the_server():
    from types import SimpleNamespace

    import numpy as np

    layout = track.LAYOUTS["convenience_store"]
    along = np.arange(0.0, 1400.0, 1.0)
    line = np.c_[np.zeros(1400), -along]
    road = SimpleNamespace(s=along, centre=line, left=line + [3.5, 0], right=line - [3.5, 0], heights=np.zeros((1400, 2)), position=lambda f: line[:, None] + (f[None, :, None] - 0.5) * [7.0, 0], surface=lambda f: np.zeros((1400, len(f))))
    names = [node.name for node in track.layout_nodes(road, None, layout, (0, 0), SimpleNamespace(sample=lambda x, y: np.zeros(len(x))))]
    assert {f"AC_{kind}_{i}" for kind in ("PIT", "START") for i in range(17)} <= set(names)
    assert {"AC_HOTLAP_START_0", "AC_AB_START_L", "AC_AB_FINISH_R"} <= set(names)


class Strip:
    def __init__(self, middle):
        middle = np.asarray(middle, float)
        self.left, self.right = middle + [-3, 0], middle + [3, 0]


def test_the_two_roads_meet_on_the_map_without_a_gap():
    linked, home = Strip([[-30, 0], [-200, -50], [-400, -300]]), Strip([[0, 5], [0, -500], [0, -900]])
    lines = track.middles([linked, home], (0, 0))
    assert lines[0][0] == pytest.approx(lines[1][0])


def test_the_course_picture_shows_every_road_and_marks_where_the_car_starts():
    lines = [np.array([[0.0, 0], [-1400, 1400]]), np.array([[0.0, 0], [0, 900]])]
    picture = np.asarray(track.card(lines, lines[1], np.array([-1400.0, 1400]))).astype(int)
    assert picture.shape == (200, 355, 4)
    orange = np.argwhere((picture[..., 0] > 240) & (picture[..., 2] < 60) & (picture[..., 3] > 200))
    seen = np.argwhere(picture[..., 3] > 60)
    assert len(orange) > 60
    assert orange[:, 0].mean() > 170 and orange[:, 1].mean() < seen[:, 1].mean()
    assert seen[:, 0].min() < 20 and seen[:, 0].min() >= 5 and seen[:, 0].max() < 195


def test_every_start_has_its_own_photo_in_the_menu():
    assert all((track.PREVIEWS / f"preview_{name}.png").exists() for name in track.LAYOUTS)
