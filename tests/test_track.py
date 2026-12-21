from futatsuzuka import track


def test_installing_forgets_only_the_old_lines_of_this_track(tmp_path, monkeypatch):
    monkeypatch.setattr(track, "game_running", lambda: False)
    game, source = tmp_path / "game", tmp_path / "made"
    (game / "content" / "tracks").mkdir(parents=True)
    source.mkdir()
    (source / "a.kn5").write_bytes(b"x")
    kept = game / "cache" / "ai_payloads" / "monza_.bin"
    old = [game / "cache" / folder / f"{track.TRACK_ID}_loop_1.bin" for folder in ("ai_alt_lanes", "ai_grids", "ai_payloads")]
    for path in (kept, *old):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"x")
    assert (track.install(source, game) / "a.kn5").exists()
    assert kept.exists() and not any(path.exists() for path in old)
