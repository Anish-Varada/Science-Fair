"""Rebuild all published tables and figures offline without re-estimation."""

import os
from pathlib import Path
import sys
import tempfile
import unittest


def main():
    sys.dont_write_bytecode = True
    root = Path(__file__).resolve().parent
    with tempfile.TemporaryDirectory() as cache:
        os.environ.setdefault("MPLCONFIGDIR", cache)
        os.environ.setdefault("XDG_CACHE_HOME", cache)
        from src.evaluation import analyze
        from src.visualization import render

        training, models = analyze()
        render(root/"figures/main", training, models)
        suite = unittest.defaultTestLoader.discover(str(root/"tests"))
        result = unittest.TextTestRunner(verbosity=1).run(suite)
        if not result.wasSuccessful() or not result.testsRun:
            raise SystemExit(1)
        print("Verified 33 stocks, 11,550 held-out returns and five figures.")


if __name__ == "__main__":
    main()
