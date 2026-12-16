import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from arena import new_game, play, summarize


class Baseline(unittest.TestCase):
    def test_purchase(self):
        game = new_game(7)
        action = game.get_create_actions()[0]
        self.assertTrue(game.is_legal("create_unit", action))
        self.assertTrue(game.apply_action("create_unit", action).accepted)
        self.assertEqual(len(game.units), 1)
        self.assertLess(game.player_gold[1], 250)

    def test_timeout(self):
        with TemporaryDirectory() as tmp:
            row = play(7, 2, Path(tmp), 1)
            self.assertEqual(row["outcome"], "timeout")
            self.assertEqual(summarize([row])["draw"], 0)

    def test_repeat(self):
        with TemporaryDirectory() as tmp:
            def run():
                row = play(7, 1, Path(tmp))
                data = json.loads(Path(row["replay"]).read_text(encoding="utf8"))
                self.assertEqual(data["game_info"]["end_reason"], row["reason"])
                self.assertEqual(len(data["actions"]), row["actions"])
                self.assertEqual(data["tempoforge"]["initial"]["units"], [])
                return [{k:v for k,v in a.items() if k != "timestamp"} for a in data["actions"]]
            self.assertEqual(run(), run())
