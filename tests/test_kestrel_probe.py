from types import SimpleNamespace
import unittest
from unittest.mock import patch
from bots.rl.kestrel_bot import threat_probe as tp


class ProbeTest(unittest.TestCase):
    def exercise(self, lose):
        game = SimpleNamespace(turn_number=5, game_over=False, end_reason=None, units=[])
        def advance(g):
            g.turn_number += 1
            if lose and g.turn_number == 9:
                g.game_over = True
                g.winner = 2
                g.end_reason = "hq_capture"
        tracer = SimpleNamespace(act=advance, turns={})
        with patch.object(tp, "HQTrace", return_value=tracer), patch.object(tp, "check"), \
             patch.object(tp, "respond"), patch.object(tp, "invaded", side_effect=lambda g, seat: g.turn_number != 7):
            return tp.probe(None, game, None, 1, 58301)

    def test_reoccupation(self):
        r = self.exercise(False)
        self.assertEqual(r["actions"], 10)
        self.assertEqual(r["first_clear"], 2)
        self.assertTrue(r["occupied"])
        self.assertFalse(r["lost_hq"])

    def test_loss_before_horizon(self):
        r = self.exercise(True)
        self.assertTrue(r["lost_hq"])
        self.assertEqual(r["actions"], 4)
        self.assertIsNone(r["occupied"])
