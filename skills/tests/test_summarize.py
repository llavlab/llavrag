"""Tests for llavrag/scripts/summarize.py on real `llavrag search --json --log-states` output.

tests/data/search-log-states.jsonl: llavrag 0.3.0 on examples/docs (two questions), source paths shortened to
examples/docs/<file> and the config block removed.
"""
from __future__ import annotations

import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "llavrag" / "scripts" / "summarize.py"
DATA = ROOT / "tests" / "data" / "search-log-states.jsonl"


def run(*args, stdin=None):
    return subprocess.run([sys.executable, "-I", str(SCRIPT), *args], input=stdin, capture_output=True, text=True,
                          timeout=30)


class SummarizeTest(unittest.TestCase):
    def test_results_view(self):
        p = run(str(DATA))
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertIn("Q: Who approves international travel for the team that runs Project Kestrel?", p.stdout)
        self.assertIn("1. p=0.979  [projects.txt]  projects  (passage 1)", p.stdout)
        self.assertIn("[rotterdam-pilot.pdf p.1]", p.stdout)
        self.assertIn("Q: Which office handles the battery supplier of the floor-cleaning platform?", p.stdout)
        self.assertIn("passages judged", p.stdout)
        self.assertNotIn("round 0:", p.stdout)

    def test_min_p_chars_and_states(self):
        p = run(str(DATA), "--min-p", "0.5", "--chars", "-1", "--states")
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertIn("more below p=0.5", p.stdout)
        self.assertNotIn("Northwind Robotics project register", p.stdout)  # --chars -1 hides passage text
        self.assertIn("round 0: 9 judged, 0 evidence passages", p.stdout)
        self.assertIn("round 2: 9 judged, 5 evidence passages", p.stdout)
        self.assertIn("final window (top 9 of 9)", p.stdout)

    def test_stdin_and_non_json(self):
        p = run(stdin="loading models...\n" + DATA.read_text().splitlines()[0] + "\n")
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertEqual(p.stdout.count("Q: "), 1)
        p = run(stdin="no json here\n")
        self.assertEqual(p.returncode, 1)
        self.assertIn("did the search use --json", p.stderr)


if __name__ == "__main__":
    unittest.main()
