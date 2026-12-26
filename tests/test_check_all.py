import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "tools"))
import check_all


def test_every_test_file_is_in_exactly_one_group():
    files = list(Path(__file__).parent.glob("test_*.py"))
    groups = check_all.shared_out(files)
    assert len(groups) == check_all.GROUPS
    assert sorted(f for some in groups for f in some) == sorted(files)


def test_all_jobs_run_and_a_failure_is_kept(tmp_path):
    work = [("good", 1.0, [sys.executable, "-c", "print('done')"]), ("bad", 1.0, [sys.executable, "-c", "raise SystemExit(3)"])]
    codes = check_all.run(work, tmp_path, free=lambda: 0.0, wait=0.05)
    assert codes == {"good": 0, "bad": 3}
    assert (tmp_path / "good.txt").read_text(encoding="utf-8").strip() == "done"
