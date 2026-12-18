import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import torch
from bots.rl.kestrel_bot import threat_trial as trial


class ThreatTest(unittest.TestCase):
    def test_home_not_other_buildings(self):
        for seat in (1, 2):
            g, _ = trial.train.setup(918203, seat, "K")
            self.assertFalse(trial.invaded(g, seat))
            x = 1 if seat == 1 else 13
            g.place_unit("W", x, x, 3-seat)
            self.assertTrue(trial.invaded(g, seat))
            self.assertFalse(trial.invaded(g, 3-seat))

    def test_rejected_prefix_and_rng(self):
        t = trial.Threat.__new__(trial.Threat)
        t.source = None
        with TemporaryDirectory() as tmp:
            t.root = Path(tmp)
            state = torch.get_rng_state()
            with patch.object(trial, "prefix", side_effect=[(None, 256), (("g", "enemy"), 43)]):
                self.assertEqual(t.start_threat(987654, 2), ("g", "enemy"))
            self.assertTrue(torch.equal(state, torch.get_rng_state()))
            log = json.loads((t.root/"starts.jsonl").read_text())
            self.assertTrue(log["hit"])
            self.assertEqual(log["attempts"], [[987654, 256], [1987654, 43]])
