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
