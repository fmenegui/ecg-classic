"""The golden-output cases: fixed pages and configurations whose digitized signals are stored in
tests/golden/*.npz. Any change of the reader's output on them fails tests/test_golden.py, so a
speed-up or a clean-up that claims to keep the results is checked, not assumed.

Regenerate (only for a deliberate change of the output, stated in the commit):
    python tests/golden/make_golden.py            # CI cases (synthetic, LITFL, tiny networks)
    python tests/golden/make_golden.py --local    # also the trained networks (local paths)
"""

from __future__ import annotations

import glob
import hashlib
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
HERE = os.path.dirname(os.path.abspath(__file__))
LITFL = os.path.join(ROOT, "benchmarks", "litfl", "images")
LOCAL_MODELS = os.environ.get("ECGDIG_GOLDEN_MODELS", "/home/claude/work/models")

# (name, page, config kwargs, needs): page = ("synth", seed, layout, degrade) or ("litfl", id)
CASES = [
    ("syn_3x4p1_none", ("synth", 11, "3x4+1", "none"), {}, ""),
    ("syn_3x4p1_med", ("synth", 12, "3x4+1", "medium"), {}, ""),
    ("syn_6x2_med", ("synth", 13, "6x2", "medium"), {}, ""),
    ("syn_12x1_light", ("synth", 14, "12x1", "light"), {}, ""),
    ("syn_3x4p3_heavy", ("synth", 15, "3x4+3", "heavy"), {}, ""),
    ("syn_fold", ("synth", 16, "3x4+1", "fold"), {}, ""),
    ("syn_6x2p1_cab", ("synth", 17, "6x2+1-cabrera", "light"), {}, ""),
    ("syn_restore", ("synth", 12, "3x4+1", "medium", 3.0), {"restore": "classical"}, ""),
    ("litfl_0002", ("litfl", "0002"), {}, ""),
    ("litfl_0081", ("litfl", "0081"), {}, ""),
    ("syn_3x4p2_light", ("synth", 18, "3x4+2", "light"), {}, ""),
    ("syn_6x2p1_med", ("synth", 19, "6x2+1", "medium"), {}, ""),
    ("syn_3x1_limb", ("synth", 20, "3x1-limb", "light"), {}, ""),
    ("syn_rot180", ("synth", 21, "3x4+1", "light", 0.0, "rot180"), {}, ""),
    ("syn_fixed_axis", ("synth", 22, "3x4+1", "medium"), {"speed": 25.0, "gain": 10.0, "layout": "3x4+1"}, ""),
    ("litfl_0017", ("litfl", "0017"), {}, ""),
    ("litfl_0050", ("litfl", "0050"), {}, ""),
    ("tiny_row_syn", ("synth", 12, "3x4+1", "medium"), {"row_model": "{tiny}/row.onnx"}, "tiny"),
    ("tiny_row_litfl", ("litfl", "0002"), {"row_model": "{tiny}/row.onnx"}, "tiny"),
    (
        "tiny_page_syn",
        ("synth", 13, "6x2", "medium"),
        {"row_model": "{tiny}/row.onnx", "page_model": "{tiny}/page.onnx"},
        "tiny",
    ),
    (
        "real_hybrid_syn",
        ("synth", 12, "3x4+1", "medium"),
        {"row_model": "{local}/row_step1.onnx", "page_model": "{local}/page3.onnx"},
        "local",
    ),
    (
        "real_hybrid_0002",
        ("litfl", "0002"),
        {"row_model": "{local}/row_step1.onnx", "page_model": "{local}/page3.onnx"},
        "local",
    ),
    (
        "real_hybrid_0081",
        ("litfl", "0081"),
        {"row_model": "{local}/row_step1.onnx", "page_model": "{local}/page3.onnx"},
        "local",
    ),
]


def page(spec):
    if spec[0] == "synth":
        from ecgdig.synth import render, synth_signals

        _, seed, layout, degrade = spec[:4]
        rng = np.random.default_rng(seed)
        sig = synth_signals(rng)
        img, _, _ = render(sig, rng, degrade=degrade, layout=layout)
        if len(spec) > 4 and spec[4]:  # extra Gaussian blur (px), for the restoration path
            import cv2

            img = cv2.GaussianBlur(img, (0, 0), spec[4])
        if len(spec) > 5 and spec[5] == "rot180":  # upside down: the orientation check
            img = np.ascontiguousarray(img[::-1, ::-1])
        return img
    import cv2

    p = glob.glob(os.path.join(LITFL, f"img_{spec[1]}.*"))[0]
    return cv2.imread(p, cv2.IMREAD_COLOR)


def config(kw, tiny_dir):
    from ecgdig import Config

    kw = {k: (v.format(tiny=tiny_dir, local=LOCAL_MODELS) if isinstance(v, str) else v) for k, v in kw.items()}
    return Config(**kw)


# Cases with a choice so close to a tie that another CPU's SIMD rounding (onnxruntime, numpy, OpenCV
# pick their kernels at run time) flips it on a short piece of one lead, even in the golden
# environment. On another machine they are compared by the share of samples that agree; on the
# machine that made them they stay md5-exact (ECGDIG_GOLDEN_EXACT=1).
# litfl_0081: on the GitHub runners (Nov 29) one piece differs by up to 0.68 mV, the rest is equal.
CPU_SENSITIVE = {"litfl_0081": 0.05}  # name -> largest share of samples allowed to differ


def local_available():
    return all(os.path.isfile(os.path.join(LOCAL_MODELS, f)) for f in ("row_step1.onnx", "page3.onnx"))


def run(name, spec, kw, tiny_dir):
    from ecgdig import digitize

    r = digitize(page(spec), config(kw, tiny_dir))
    s = np.asarray(r["signals"], np.float64)
    return dict(signals=s.astype(np.float32), layout=str(r.get("layout")), digest=digest(s))


def digest(s):
    s = np.nan_to_num(np.asarray(s, np.float64), nan=-99.0)
    return hashlib.md5(np.round(s, 6).tobytes()).hexdigest()


def path(name):
    return os.path.join(HERE, f"{name}.npz")


if ROOT not in sys.path:
    sys.path.insert(0, ROOT)


# --- the golden environment ------------------------------------------------------------------
# The stored outputs are defined for one set of library versions (requirements/golden.txt):
# another OpenCV or numpy release rounds differently and can change a fragile choice.
ENV_FILE = os.path.join(HERE, "env.json")
ENV_MODULES = {  # module -> distribution name in requirements/golden.txt
    "numpy": "numpy",
    "scipy": "scipy",
    "cv2": "opencv-python-headless",
    "skimage": "scikit-image",
    "PIL": "pillow",
    "onnxruntime": "onnxruntime",
}


def env_versions():
    """{distribution: version} of the libraries the reading depends on, as imported now."""
    import importlib

    out = {}
    for mod, dist in ENV_MODULES.items():
        try:
            v = importlib.import_module(mod).__version__
        except ImportError:
            v = None
        out[dist] = v.split("+")[0] if v else None
    return out


def env_recorded():
    import json

    with open(ENV_FILE) as f:
        return json.load(f)


def env_differences():
    """[(distribution, recorded, current)] where this environment is not the golden one."""
    rec, cur = env_recorded(), env_versions()
    return [(k, rec.get(k), cur.get(k)) for k in sorted(set(rec) | set(cur)) if _norm(rec.get(k)) != _norm(cur.get(k))]


def _norm(v):
    # opencv-python-headless 5.0.0.93 reports cv2.__version__ 5.0.0
    return ".".join(v.split(".")[:3]) if v else v
