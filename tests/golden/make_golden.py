"""Write tests/golden/<case>.npz from the current code (see cases.py). Use only for a deliberate
change of the reader's output, and say so in the commit."""

import argparse
import os
import sys
import tempfile
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import cases  # noqa: E402
import numpy as np  # noqa: E402
import tinymodels  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--local", action="store_true", help="also the cases with the trained networks")
    ap.add_argument("--only", default="", help="comma-separated case names")
    ap.add_argument("--out", default="", help="write here instead of tests/golden (the differential check)")
    ap.add_argument(
        "--new-env", action="store_true", help="the library versions changed on purpose: record this environment"
    )
    a = ap.parse_args()
    if a.out:
        os.makedirs(a.out, exist_ok=True)
        cases.GOLDEN_DIR = a.out
    diff = (
        []
        if a.out
        else (cases.env_differences() if os.path.isfile(cases.ENV_FILE) else [("(none recorded)", None, None)])
    )
    if diff and not a.new_env:
        sys.exit(
            "this is not the golden environment (requirements/golden.txt): "
            + ", ".join(f"{d} {cur} (golden {rec})" for d, rec, cur in diff)
            + "\ninstall it with `pip install -c requirements/golden.txt ...`, or pass --new-env after updating "
            "requirements/golden.txt, and regenerate every case"
        )
    if a.new_env:
        import json

        with open(cases.ENV_FILE, "w") as f:
            json.dump(cases.env_versions(), f, indent=1, sort_keys=True)
            f.write("\n")
    only = set(filter(None, a.only.split(",")))
    tiny = tempfile.mkdtemp()
    tinymodels.build(tiny)
    for name, spec, kw, needs in cases.CASES:
        if only and name not in only:
            continue
        if needs == "local" and not (a.local and cases.local_available()):
            continue
        t = time.time()
        try:
            r = cases.run(name, spec, kw, tiny)
        except Exception as e:  # the parent commit's reader may not know a case added since
            if not a.out:
                raise
            print(f"{name:20s} not read by this reader ({type(e).__name__}: {e})", flush=True)
            continue
        np.savez_compressed(cases.path(name), signals=r["signals"], layout=r["layout"], digest=r["digest"])
        print(f"{name:20s} {r['layout']:14s} {r['digest']} {time.time() - t:5.1f}s", flush=True)


if __name__ == "__main__":
    main()
