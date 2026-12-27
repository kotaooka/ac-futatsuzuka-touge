import io
import threading
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from futatsuzuka import fetch


def packed(name):
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w") as z:
        z.writestr(name, b"0123456789" * 500)
    return out.getvalue()


@pytest.fixture
def server():
    state = {"asked": [], "cut": set(), "gone": set(), "junk": set()}

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            state["asked"].append(self.path)
            if self.path in state["gone"]:
                self.send_error(404)
                return
            body = b"not a zip" if self.path in state["junk"] else packed("sheet.tif")
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body[: len(body) // 2] if self.path in state["cut"] else body)

        def log_message(self, *args):
            pass

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    state["base"] = f"http://127.0.0.1:{httpd.server_port}"
    yield state
    httpd.shutdown()
    httpd.server_close()


PLAN = [("grd25", "09KC8678"), ("grd25", "09KC8679"), ("ortho", "09KC8678")]


def files(folder):
    return sorted(p.relative_to(folder).as_posix() for p in folder.rglob("*") if p.is_file())


def test_every_planned_sheet_is_saved(server, tmp_path):
    fetch.fetch(tmp_path, PLAN, server["base"])
    assert files(tmp_path) == ["grd25/09KC8678.zip", "grd25/09KC8679.zip", "ortho/09KC8678.zip"]
    assert fetch.missing(tmp_path, PLAN) == []


@pytest.mark.parametrize("fault", ["cut", "gone", "junk"])
def test_a_failed_sheet_leaves_no_broken_file_and_is_named(server, tmp_path, fault):
    server[fault].add("/grd25/09KC8679.zip")
    with pytest.raises(fetch.Incomplete, match="grd25/09KC8679"):
        fetch.fetch(tmp_path, PLAN, server["base"])
    assert "grd25/09KC8679.zip" not in files(tmp_path)
    assert not [f for f in files(tmp_path) if not f.endswith(".zip")]
    assert fetch.missing(tmp_path, PLAN) == [("grd25", "09KC8679")]


def test_a_second_run_asks_only_for_what_is_missing(server, tmp_path):
    server["cut"].add("/grd25/09KC8679.zip")
    with pytest.raises(fetch.Incomplete):
        fetch.fetch(tmp_path, PLAN, server["base"])
    server["cut"].clear()
    server["asked"].clear()
    fetch.fetch(tmp_path, PLAN, server["base"])
    assert server["asked"] == ["/grd25/09KC8679.zip"]


def test_missing_data_stops_with_the_sheet_numbers(tmp_path):
    with pytest.raises(fetch.Incomplete, match="grd25/09KC8678.*ortho/09KC8678"):
        fetch.require(tmp_path, PLAN)


def test_the_plan_covers_the_sheets_of_both_roads_and_points_only_along_them():
    kinds = {k: [s for kind, s in fetch.PLAN if kind == k] for k in ("grd25", "grd50", "ortho", "lp")}
    assert [len(kinds[k]) for k in ("grd25", "grd50", "ortho", "lp")] == [12 + 15 + 14, 12 + 15 + 14, 12 + 15 + 14, 6 + 12 + 8]
    assert set(kinds["lp"]) < set(kinds["grd25"])


def test_without_agreement_nothing_is_downloaded(server, tmp_path, capsys):
    assert fetch.run(tmp_path, agree=False, base=server["base"], plan=PLAN) is False
    assert files(tmp_path) == [] and server["asked"] == []
    assert "09KC8679" in capsys.readouterr().out


def test_a_write_that_stops_half_way_leaves_nothing_behind(tmp_path):
    def stopped(file):
        file.write(b"half")
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        fetch.store(tmp_path / "a" / "tile.png", stopped)
    assert files(tmp_path) == []
    fetch.store(tmp_path / "a" / "tile.png", lambda file: file.write(b"whole"))
    assert files(tmp_path) == ["a/tile.png"] and (tmp_path / "a" / "tile.png").read_bytes() == b"whole"
