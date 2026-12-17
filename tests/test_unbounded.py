import unittest
from unittest.mock import patch
from pathlib import Path
from decision_space.tree import start, choices
from decision_space.resources import check, MAX_FILE


class UnboundedPlay(unittest.TestCase):
    def test_two_routes_per_player_return_to_start(self):
        g = start()
        def take(kind, dst=None):
            nonlocal g
            edge = next(e for e in choices(g) if e.kind==kind and e.dst==dst
                        and (kind!="create_unit" or e.unit=="W"))
            g = edge.apply(g)
        for pos in ((2,1),(13,12)):
            take("create_unit",pos)
            take("end_turn")
        for k in range(25):
            for pos in ((2,k%2+2),(13,11-(k//2)%2),(2,1),(13,12)):
                take("move",pos)
                take("end_turn")
        self.assertEqual(g.turn_number,51)
        self.assertFalse(g.game_over)
        self.assertIsNone(g.max_turns)

    def test_resource_stop(self):
        with patch("psutil.virtual_memory") as mem:
            mem.return_value.available=1
            with self.assertRaises(RuntimeError):
                check(Path("out"))
        with self.assertRaises(RuntimeError):
            check(Path("out"), MAX_FILE)
