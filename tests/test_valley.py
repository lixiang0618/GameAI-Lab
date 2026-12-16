import unittest
from demo import VALLEY, Match


class ValleyTests(unittest.TestCase):
    def test_terrain(self):
        self.assertEqual(len(VALLEY), 15)
        self.assertTrue(all(len(row) == 15 for row in VALLEY))
        self.assertEqual({t[0] for row in VALLEY for t in row}, set("pfmrwohtb"))
        for y, row in enumerate(VALLEY):
            for x, tile in enumerate(row):
                self.assertEqual(tile.translate(str.maketrans("12", "21")), VALLEY[14-y][14-x])

    def test_limits_and_turn(self):
        for large, valley, limit in [(False,False,40),(True,False,40),(False,True,120)]:
            m = Match("SimpleBot", "人类", 7, large, valley)
            self.assertEqual(m.game.max_turns, limit)
            m.advance()
            while m.frames:
                m.advance()
            self.assertEqual(m.game.current_player, 2)
            self.assertTrue(list(m.actions()))
