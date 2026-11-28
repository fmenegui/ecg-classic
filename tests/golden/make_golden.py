"""Write tests/golden/<case>.npz from the current code (see cases.py). Use only for a deliberate
change of the reader's output, and say so in the commit."""
import argparse
import os
import sys
import tempfile
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np  # noqa: E402

import cases  # noqa: E402
import tinymodels  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--local", action="store_true", help="also the cases with the trained networks")
    ap.add_argument("--only", default="", help="comma-separated case names")
    a = ap.parse_args()
    only = set(filter(None, a.only.split(",")))
    tiny = tempfile.mkdtemp()
    tinymodels.build(tiny)
    for name, spec, kw, needs in cases.CASES:
        if only and name not in only:
            continue
        if needs == "local" and not (a.local and cases.local_available()):
            continue
        t = time.time()
        r = cases.run(name, spec, kw, tiny)
        np.savez_compressed(cases.path(name), signals=r["signals"], layout=r["layout"], digest=r["digest"])
        print(f"{name:20s} {r['layout']:14s} {r['digest']} {time.time() - t:5.1f}s", flush=True)


if __name__ == "__main__":
    main()
