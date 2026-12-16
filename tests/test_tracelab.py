"""TraceLab receipts must remain reproducible without the optional forge environment."""
from pathlib import Path
import subprocess
import sys
import unittest


class TestTraceLab(unittest.TestCase):
    def test_saved_groups(self):
        result = subprocess.run(
            [sys.executable, "-B", "-m", "cortex_lab.tracelab", "verify"],
            cwd=Path(__file__).resolve().parents[1], capture_output=True, text=True,
            timeout=60,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("PASS 36864", result.stdout)
