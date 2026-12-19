"""No undefined names anywhere in src/ or scripts/.

Python only notices a missing import when the line runs, so a path no test reaches can be broken while the suite is green
(PR #87 dropped an import that only run_planning(record=True) uses: 398 tests passed). pyflakes reads the code without
running it. Only undefined names fail here; unused imports and style are not this test's business."""
from pathlib import Path

import pytest

api = pytest.importorskip("pyflakes.api", reason="pyflakes is in the dev dependency group: run `uv sync`")
from pyflakes import messages  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
BAD = (messages.UndefinedName, messages.UndefinedLocal, messages.UndefinedExport)


class Collect:
    def __init__(self):
        self.found = []

    def flake(self, m):
        if isinstance(m, BAD):
            self.found.append(str(m))

    def unexpectedError(self, filename, msg):
        self.found.append(f"{filename}: {msg}")

    def syntaxError(self, filename, msg, lineno, offset, text):
        self.found.append(f"{filename}:{lineno}: {msg}")


def undefined(code: str, name: str) -> list:
    c = Collect()
    api.check(code, name, reporter=c)
    return c.found


def test_no_undefined_names():
    files = sorted(p for d in ("src", "scripts") for p in (REPO / d).rglob("*.py"))
    assert len(files) > 20, "the scan found almost no files: wrong folder?"
    found = [m for p in files for m in undefined(p.read_text(), str(p.relative_to(REPO)))]
    assert not found, "\n".join(found)


def test_the_scan_catches_a_lost_import():
    body = "def run(record=False):\n    return PlanRecorder() if record else None\n"
    assert any("PlanRecorder" in m for m in undefined(body, "lost.py"))
    assert not undefined("from x import PlanRecorder\n" + body, "kept.py")
