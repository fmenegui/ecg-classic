"""The master plan stays where every session finds it: CLAUDE.md points to it, and its §0 holds a
checklist of next steps."""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_claude_md_points_to_the_plan():
    text = (ROOT / "CLAUDE.md").read_text()
    assert "## The plan" in text and "docs/master-plan.md" in text


def test_plan_has_status_checklist_and_board():
    plan = (ROOT / "docs" / "master-plan.md").read_text()
    m = re.search(r"^## 0\. Status and next steps\n(.*?)^## 1\.", plan, re.S | re.M)
    assert m, "docs/master-plan.md needs its '## 0. Status and next steps' section first"
    status = m.group(1)
    assert re.search(r"^- \[ \] ", status, re.M), "no open item left: write the next steps"
    assert re.search(r"^- \[x\] ", status, re.M)
    assert "https://claude.ai/artifact/" in plan  # the Whiteboard
    for doc in ("docs/README.md", "README.md"):
        assert "master-plan.md" in (ROOT / doc).read_text()
