"""Run the complete offline analysis in a new directory and compare it with the record."""

import argparse
import csv
import hashlib
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
STAGES = ("phase1.py", "main.py", "phase2.py", "phase3.py", "phase4.py",
          "validation.py", "verification.py", "advantage.py")
DAILY = Path("results/phase4_daily.csv")


def digest(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def check_data(root=ROOT):
    for entry in (root / "data/SHA256SUMS").read_text().splitlines():
        expected, name = entry.split()
        path = root / "data" / name
        if not path.is_file() or digest(path) != expected:
            raise ValueError(f"{name} missing or changed. See data/README.md for the frozen input requirements.")


def compare_csv(original, rebuilt):
    """Require identical labels, order and dimensions, allowing only small float differences."""
    with original.open(newline="") as a, rebuilt.open(newline="") as b:
        for line, (left, right) in enumerate(zip(csv.reader(a), csv.reader(b), strict=True), 1):
            for col, (x, y) in enumerate(zip(left, right, strict=True), 1):
                if x == y:
                    continue
                try:
                    if math.isclose(float(x), float(y), rel_tol=1e-7, abs_tol=1e-9):
                        continue
                except ValueError:
                    pass
                raise ValueError(f"{original.name}, line {line}, column {col}: {x!r} vs {y!r}")


def compare(root, run, robustness=False):
    from PIL import Image, ImageChops

    files = sorted(p.relative_to(run) for f, ext in [("results", "*.csv"), ("figures", "*.png"),
                                                    ("figures", "*.pdf")]
                   for p in (run / f).rglob(ext))
    manifests = ["docs/reference.sha256"]
    if robustness:
        manifests.append("docs/robustness.sha256")
    expected = {Path(line.split()[1]): line.split()[0]
                for manifest in manifests for line in (root / manifest).read_text().splitlines()}
    if set(files) != set(expected):
        raise ValueError(f"Unexpected or missing outputs: {set(files) ^ set(expected)}")
    identical = 0
    for name in files:
        old, new = root/name, run/name
        if name.suffix == ".png":
            with Image.open(new) as im:
                im.load()
                if im.width < 1000 or im.height < 800 or im.convert("L").getextrema()[0] >= 245:
                    raise ValueError(f"Empty or undersized figure: {name}")
        if name == DAILY and not old.exists():
            # The local per-day series stays out of Git. It is regenerated and tested.
            if digest(new) != expected[name]:
                raise ValueError("Daily export differs from recorded checksum. Inspect the retained run.")
        elif digest(old) != expected[name]:
            raise ValueError(f"Published reference changed: {name}")
        if digest(new) == expected[name]:
            identical += 1
        elif name.suffix == ".csv":
            compare_csv(old, new)
            print(f"Within numeric tolerance: {name}")
        elif name.suffix == ".pdf":
            raise ValueError(f"Vector output differs: {name}. Inspect the retained run.")
        else:
            with Image.open(old) as a, Image.open(new) as b:
                if a.size != b.size or ImageChops.difference(a.convert("RGB"), b.convert("RGB")).getbbox():
                    raise ValueError(f"Figure pixels differ: {name}. Inspect the retained run.")
            print(f"Same pixels, different PNG metadata: {name}")
    print(f"Matched {len(files)} reference outputs, {identical} byte-identical.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--robustness", action="store_true", help="also run the 35-asset supplement")
    expanded = parser.parse_args().robustness
    check_data()
    scratch = ROOT / ".reproduction"
    scratch.mkdir(exist_ok=True)
    run = Path(tempfile.mkdtemp(prefix="run-", dir=scratch))
    print(f"Isolated output: {run.relative_to(ROOT)}", flush=True)
    for folder in ("src", "tests", "data", "figures", "results", "docs"):
        (run/folder).mkdir()
    patterns = ["*.py", "src/*.py", "tests/*.py", "data/SHA256SUMS",
                "data/TSLA.csv", "data/daily.csv", "docs/reference.sha256"]
    if expanded:
        (run/"data/robustness").mkdir()
        patterns.append("data/robustness.sha256")
        for line in (ROOT/"data/robustness.sha256").read_text().splitlines():
            expected, name = line.split()
            if not (ROOT/name).is_file() or digest(ROOT/name) != expected:
                raise ValueError(f"{name} missing or changed. See docs/robustness_data.md")
            patterns.append(name)
    for pattern in patterns:
        for source in ROOT.glob(pattern):
            if not expanded and source.name == "test_robustness.py":
                continue
            shutil.copyfile(source, run/source.relative_to(ROOT))
    env = dict(os.environ, MPLCONFIGDIR=str(run/".mplconfig"),
               XDG_CACHE_HOME=str(run/".cache"), PYTHONHASHSEED="0")
    def execute(*args):
        print("Running", *args, flush=True)
        subprocess.run([sys.executable, "-u", *args], cwd=run, env=env, check=True)

    for stage in STAGES:
        execute(stage)
        if stage == "phase2.py":
            execute("-c", "from src.surge import make_surge; make_surge('figures/S3_gme_january_2021.png')")
    if expanded:
        execute("robustness.py")
    execute("-m", "unittest", "discover", "-s", "tests", "-v")
    check_data(run)
    check_data()
    compare(ROOT, run, expanded)
    print("Reproduction passed. The recorded tables and figures agree with the regenerated analysis.")


if __name__ == "__main__":
    main()
