"""Automated zero-drift version & navigation synchronization guard across CORTEX docs & code."""

from __future__ import annotations

import json
import re
import unittest
from pathlib import Path

from cortex_lab import __version__

REPO = Path(__file__).resolve().parent.parent


class TestVersionAndDocsSync(unittest.TestCase):
    def test_single_source_of_truth_version_sync(self) -> None:
        ver = __version__
        major_minor = ".".join(ver.split(".")[:2])

        pyproj = (REPO / "pyproject.toml").read_text(encoding="utf-8")
        m = re.search(r'^version\s*=\s*"([^"]+)"', pyproj, re.M)
        self.assertTrue(m and m.group(1) == ver, f"pyproject.toml version drift: {m.group(1) if m else None} != {ver}")

        idx_html = (REPO / "index.html").read_text(encoding="utf-8")
        self.assertIn(f"v{ver}", idx_html[:1000])
        self.assertIn(f"v{major_minor} STUDIO", idx_html[:2000])

        readme = (REPO / "README.md").read_text(encoding="utf-8")
        self.assertIn(f"v{ver}", readme[:5000])
        self.assertIn("modular-geometric-brain.html", readme[:3000])

        mc = (REPO / "MODEL_CARD.md").read_text(encoding="utf-8")
        self.assertIn(f"v{ver}", mc[:400])

        prog = json.loads((REPO / "data" / "ai_understanding_progress.json").read_text(encoding="utf-8"))
        self.assertEqual(prog["current_version"], f"v{ver}")
        prog_html = (REPO / "docs" / "progress.html").read_text(encoding="utf-8")
        self.assertIn(f"v{ver}", prog_html[:1200])

        docs_idx = (REPO / "docs" / "index.html").read_text(encoding="utf-8")
        self.assertIn(f"v{ver}", docs_idx[:2200])

        paper3 = REPO / "docs" / "modular-geometric-brain.html"
        self.assertTrue(paper3.exists(), "Paper III HTML missing")
        paper4 = REPO / "docs" / "living-modular-brain.html"
        self.assertTrue(paper4.exists(), "Paper IV HTML missing")
        paper5 = REPO / "docs" / "modular-anatomical-ai.html"
        self.assertTrue(paper5.exists(), "Paper V HTML missing")
        paper6 = REPO / "docs" / "self-growing-modular-intelligence.html"
        self.assertTrue(paper6.exists(), "Paper VI HTML missing")
        paper7 = REPO / "docs" / "beyond-chain-of-thought-external-bbh.html"
        self.assertTrue(paper7.exists(), "Paper VII HTML missing")
        paper8 = REPO / "docs" / "full-bbh27-blind-modular-brain.html"
        self.assertTrue(paper8.exists(), "Paper VIII HTML missing")
        paper9 = REPO / "docs" / "neural-cpu-algebraic-coprocessor.html"
        self.assertTrue(paper9.exists(), "Paper IX HTML missing")
        paper10 = REPO / "docs" / "symbiotic-artificial-cognition.html"
        self.assertTrue(paper10.exists(), "Paper X HTML missing")
        paper11 = REPO / "docs" / "symbiotic-artificial-cognition-v2.html"
        self.assertTrue(paper11.exists(), "Paper XI HTML missing")
        paper12 = REPO / "docs" / "living-modular-intelligence-v3.html"
        self.assertTrue(paper12.exists(), "Paper XII HTML missing")
        self.assertIn(f"v{major_minor}", paper12.read_text(encoding="utf-8")[:2000])

    def test_unified_docs_navigation_links(self) -> None:
        docs_dir = REPO / "docs"
        for html_file in sorted(docs_dir.glob("*.html")):
            txt = html_file.read_text(encoding="utf-8")
            self.assertIn("modular-geometric-brain.html", txt, f"{html_file.name} missing Paper III nav link")
            self.assertIn("living-modular-brain.html", txt, f"{html_file.name} missing Paper IV nav link")
            self.assertIn("modular-anatomical-ai.html", txt, f"{html_file.name} missing Paper V nav link")
            self.assertIn("self-growing-modular-intelligence.html", txt, f"{html_file.name} missing Paper VI nav link")
            self.assertIn("beyond-chain-of-thought-external-bbh.html", txt, f"{html_file.name} missing Paper VII nav link")
            self.assertIn("full-bbh27-blind-modular-brain.html", txt, f"{html_file.name} missing Paper VIII nav link")
            self.assertIn("neural-cpu-algebraic-coprocessor.html", txt, f"{html_file.name} missing Paper IX nav link")
            self.assertIn("symbiotic-artificial-cognition.html", txt, f"{html_file.name} missing Paper X nav link")
            self.assertIn("symbiotic-artificial-cognition-v2.html", txt, f"{html_file.name} missing Paper XI nav link")
            self.assertIn("living-modular-intelligence-v3.html", txt, f"{html_file.name} missing Paper XII nav link")
            self.assertIn("obliteratus-kimi-k31-review.html", txt, f"{html_file.name} missing Kimi 2.8T Audit link")

