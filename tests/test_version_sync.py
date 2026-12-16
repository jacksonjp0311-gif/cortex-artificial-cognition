"""Automated zero-drift version & navigation synchronization guard across CORTEX docs & code."""

from __future__ import annotations

import json
import re
from pathlib import Path

from cortex_lab import __version__

REPO = Path(__file__).resolve().parent.parent


def test_single_source_of_truth_version_sync():
    ver = __version__
    major_minor = ".".join(ver.split(".")[:2])

    # 1. pyproject.toml
    pyproj = (REPO / "pyproject.toml").read_text(encoding="utf-8")
    m = re.search(r'^version\s*=\s*"([^"]+)"', pyproj, re.M)
    assert m and m.group(1) == ver, f"pyproject.toml version drift: {m.group(1) if m else None} != {ver}"

    # 2. Studio index.html
    idx_html = (REPO / "index.html").read_text(encoding="utf-8")
    assert f"v{ver}" in idx_html[:1000], f"index.html title missing v{ver}"
    assert f"v{major_minor} STUDIO" in idx_html[:2000], f"index.html brand-ver missing v{major_minor} STUDIO"

    # 3. README.md
    readme = (REPO / "README.md").read_text(encoding="utf-8")
    assert f"v{ver}" in readme[:3500], f"README.md header/badges missing v{ver}"
    assert "modular-geometric-brain.html" in readme[:2500], "README.md missing Paper III link"

    # 4. MODEL_CARD.md
    mc = (REPO / "MODEL_CARD.md").read_text(encoding="utf-8")
    assert f"v{ver}" in mc[:400], f"MODEL_CARD.md header missing v{ver}"

    # 5. Progress Tracker JSON + generated HTML
    prog = json.loads((REPO / "data" / "ai_understanding_progress.json").read_text(encoding="utf-8"))
    assert prog["current_version"] == f"v{ver}", f"progress JSON drift: {prog['current_version']} != v{ver}"
    prog_html = (REPO / "docs" / "progress.html").read_text(encoding="utf-8")
    assert f"v{ver}" in prog_html[:1200], f"docs/progress.html missing v{ver}"

    # 6. Open Letter (docs/index.html) & Paper III (docs/modular-geometric-brain.html)
    docs_idx = (REPO / "docs" / "index.html").read_text(encoding="utf-8")
    assert f"v{ver}" in docs_idx[:1800], f"docs/index.html missing v{ver}"

    paper3 = REPO / "docs" / "modular-geometric-brain.html"
    assert paper3.exists(), "Paper III HTML page docs/modular-geometric-brain.html missing"
    p3_txt = paper3.read_text(encoding="utf-8")
    assert f"v{major_minor}" in p3_txt[:2000], f"docs/modular-geometric-brain.html missing v{major_minor}"


def test_unified_docs_navigation_links():
    docs_dir = REPO / "docs"
    for html_file in sorted(docs_dir.glob("*.html")):
        txt = html_file.read_text(encoding="utf-8")
        assert "modular-geometric-brain.html" in txt, f"{html_file.name} missing Paper III navigation link"
        assert "obliteratus-kimi-k31-review.html" in txt, f"{html_file.name} missing Kimi 2.8T Audit link"
