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
