"""benchmarks/fetch_model.sh: release assets get the names the evaluation workflows look for."""

import os
import stat
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _fake_gh(tmp_path):
    """A gh stub: `release download TAG ... -D DIR` writes the row release's assets; it logs its calls."""
    gh = tmp_path / "bin" / "gh"
    gh.parent.mkdir()
    gh.write_text(
        "#!/usr/bin/env bash\n"
        'echo "$@" >> "$GH_LOG"\n'
        'd=""; prev=""; for a in "$@"; do [ "$prev" = "-D" ] && d="$a"; prev="$a"; done\n'
        'if [ "$1" = release ]; then echo onnx > "$d/row.onnx"; echo "{\\"xup\\": 2}" > "$d/row.json"; fi\n'
        'if [ "$1" = run ]; then mkdir -p "$d/art"; echo onnx > "$d/art/trace_seg.onnx"; fi\n'
    )
    gh.chmod(gh.stat().st_mode | stat.S_IEXEC)
    return dict(os.environ, PATH=f"{gh.parent}:{os.environ['PATH']}", GH_LOG=str(tmp_path / "log"))


def test_release_and_run(tmp_path):
    env = _fake_gh(tmp_path)
    sh = str(ROOT / "benchmarks" / "fetch_model.sh")
    subprocess.run(["bash", sh, "release:row-step1", str(tmp_path / "r")], check=True, env=env, capture_output=True)
    assert sorted(p.name for p in (tmp_path / "r").iterdir()) == ["meta.json", "trace_seg.onnx"]
    subprocess.run(["bash", sh, "45935753835", str(tmp_path / "a")], check=True, env=env, capture_output=True)
    assert (tmp_path / "a" / "art" / "trace_seg.onnx").is_file()
    log = (tmp_path / "log").read_text()
    assert "release download row-step1 -R fmenegui/ecgdig-models" in log and "run download 45935753835" in log
    for bad in ("release:../x", "12ab", ""):
        r = subprocess.run(["bash", sh, bad, str(tmp_path / "b")], env=env, capture_output=True)
        assert r.returncode != 0
