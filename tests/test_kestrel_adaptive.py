import unittest
from random import Random
from collections import defaultdict, deque, Counter
from bots.rl.kestrel_bot.adaptive import Adaptive, weight


class AdaptiveTest(unittest.TestCase):
    def test_weight(self):
        self.assertGreater(weight(["loss"]), weight(["open"]))
        self.assertGreater(weight(["open"]), weight(["win"]))
        self.assertGreater(weight(["win"] * 12), 0)

    def test_schedule(self):
        league = Adaptive.__new__(Adaptive)
        league.starts = 0
        league.results = defaultdict(lambda: deque(maxlen=12))
        league.anchor, league.recent, league.champion = "a", "r", "c"
        league.history = ["h"]
        league.load = lambda p: p
        for group in ("recent", "champion", "history", "anchor"):
            league.observe([dict(group=group, result="win")] * 12)
        league.observe([dict(group="anchor", result="loss")] * 12)
        rng = Random(7)
        counts = Counter(league.choose(rng)[2] for _ in range(1000))
        self.assertTrue(400 < counts["anchor"] <= 500)
        for group in ("recent", "champion", "history", "baseline", "recovery"):
            self.assertGreaterEqual(counts[group], 100)
