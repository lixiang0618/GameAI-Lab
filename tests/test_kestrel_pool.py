from collections import defaultdict
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import json
import unittest
from bots.rl.kestrel_bot.pool_trial import Historical, PFSP


class TestPool(unittest.TestCase):
    def test_weights(self):
        for cls in (Historical, PFSP):
            p = cls.__new__(cls)
            p.scores = defaultdict(list)
            p.observe([dict(version=x, result=x) for x in ("loss","win","draw","open")])
            self.assertEqual(p.weight("open"), p.weight("draw"))
            self.assertEqual(p.weight("loss") > p.weight("win"), cls is PFSP)
            self.assertGreater(p.weight("win"), 0)

    def test_unique_versions(self):
        with TemporaryDirectory() as tmp:
            p = Historical.__new__(Historical)
            p.root = Path(tmp)
            p.starts = 0
            p.origin = p.recent = SimpleNamespace(version="seed")
            p.champion = SimpleNamespace(version="champ")
            p.anchor = SimpleNamespace(version="old")
            self.assertEqual(p.choose(Random(5))[0], "self")
            p.recent = SimpleNamespace(version="new")
            p.choose(Random(6))
            rows = list(map(json.loads, (p.root/"choices.jsonl").read_text().splitlines()))
            for n, row in enumerate(rows, 3):
                self.assertEqual(len(row["probabilities"]), n)
                self.assertEqual(set(row["probabilities"].values()), {1/n})
