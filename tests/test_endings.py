import csv
import unittest
from collections import Counter
from pathlib import Path


class PublishedEndings(unittest.TestCase):
    def test_terminal_coverage(self):
        with Path("docs/tree/endings.csv").open() as f:
            rows = list(csv.DictReader(f))
        self.assertEqual({(int(r["opening"]), r["mode"]) for r in rows},
                         {(i,m) for i in range(1,652) for m in ("unit","hq")})
        self.assertEqual(Counter(r["reason"] for r in rows), {"elimination":719,"hq_capture":651})
        self.assertEqual(len({r["node"] for r in rows}),len(rows))
        self.assertEqual({r["winner"] for r in rows if r["opening"]=="39" and r["mode"]=="unit"},{"1","2"})
