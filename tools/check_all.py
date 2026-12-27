import argparse
import ctypes
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PARTS = ("ground", "akigawa", "circuit")
SPARE = 8.0
GROUPS = 4


class Memory(ctypes.Structure):
    _fields_ = [("size", ctypes.c_ulong), ("load", ctypes.c_ulong), *((name, ctypes.c_ulonglong) for name in ("total", "free", "pages", "free_pages", "space", "free_space", "more"))]


def free_memory():
    if os.name != "nt":
        return os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE") / 2**30
    seen = Memory(size=ctypes.sizeof(Memory))
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(seen))
    return seen.free / 2**30


def shared_out(files, groups=GROUPS):
    out = [[] for _ in range(groups)]
    for file in sorted(files, key=lambda f: (-f.stat().st_size, f.name)):
        min(out, key=lambda some: sum(f.stat().st_size for f in some)).append(file)
    return [some for some in out if some]


def jobs(parts, root=ROOT):
    python = sys.executable
    out = [("colliders", 12.0, [python, "tools/check_colliders.py"]), ("fit", 10.0, [python, "tools/check_fit.py"]), ("paint", 4.0, [python, "tools/check_paint.py"])]
    out += [(f"objects_{part}", 14.0, [python, "tools/check_objects.py", "--part", part]) for part in parts]
    for k, files in enumerate(shared_out((root / "tests").glob("test_*.py"))):
        out.append((f"tests_{k}", 3.0, [python, "-m", "pytest", "-q", *(str(f.relative_to(root)) for f in files)]))
    return out


def run(work, folder, free=free_memory, wait=1.0):
    folder.mkdir(parents=True, exist_ok=True)
    waiting, going, codes = list(work), {}, {}
    while waiting or going:
        for name, (process, _, began, need) in list(going.items()):
            if process.poll() is not None:
                codes[name] = process.returncode
                del going[name]
                print(f"{'OK  ' if process.returncode == 0 else 'FAIL'} {name}：{time.time() - began:.0f} s（{folder / name}.txt）", flush=True)
        held = sum(need * max(0.0, 1 - (time.time() - began) / 40) for _, _, began, need in going.values())
        fits = next((job for job in waiting if not going or free() - held - job[1] > SPARE), None)
        if fits:
            waiting.remove(fits)
            name, need, command = fits
            with open(folder / f"{name}.txt", "wb") as file:
                process = subprocess.Popen(command, cwd=ROOT, stdout=file, stderr=subprocess.STDOUT, env={**os.environ, "PYTHONPATH": "src", "PYTHONUTF8": "1"})
            going[name] = process, file, time.time(), need
        else:
            time.sleep(wait)
    return codes


def main():
    parser = argparse.ArgumentParser(description="書き出したコースの検査とテストを、空きメモリを見て同時に走らせる")
    parser.add_argument("--parts", nargs="*", choices=PARTS, default=PARTS)
    parser.add_argument("--out", type=Path, default=ROOT / "build" / "checks")
    args = parser.parse_args()
    began = time.time()
    codes = run(jobs(args.parts), args.out)
    print(f"{sum(code == 0 for code in codes.values())}/{len(codes)} 合格、{time.time() - began:.0f} s")
    raise SystemExit(1 if any(codes.values()) else 0)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
