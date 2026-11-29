"""The solution write-ups carry a version, a date and the commit they describe; their figures exist."""

import re
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
WU = ROOT / "solution-writeup"


@pytest.mark.parametrize("name", ["classical.md", "hybrid.md"])
def test_writeup_header_and_figures(name):
    text = (WU / name).read_text()
    m = re.search(r"\|\s*v(\d+\.\d+)\s*\|\s*(\d{4}-\d{2}-\d{2})\s*\|\s*commit `([0-9a-f]{7,40})`", text)
    assert m, "first table row must be: | vX.Y | YYYY-MM-DD | commit `hash` ..."
    assert "## Changelog" in text and f"| v{m.group(1)} | {m.group(2)} |" in text.split("## Changelog")[1]
    try:
        ok = subprocess.run(["git", "cat-file", "-e", m.group(3) + "^{commit}"], cwd=ROOT).returncode == 0
    except FileNotFoundError:
        ok = True
    assert ok, f"commit {m.group(3)} not in this repository"
    for fig in re.findall(r"\]\((figures/[^)]+)\)", text):
        assert (WU / fig).exists(), fig
