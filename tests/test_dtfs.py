import unittest
from itertools import product
from arena import new_game
from dtfs import SeizeState, seize


def project(g, u, t):
    return SeizeState(g.current_player, u.player, u.health, u.paralyzed_turns,
                      u.can_move, u.can_attack, u.is_hasted, u.haste_refreshed,
                      u.has_moved, u.distance_moved, t.type, t.player, t.health,
                      t.max_health, t.regenerating, g.game_over, g.winner, g.end_reason)


class Differential(unittest.TestCase):
    def test_seize(self):
        for owner, points, haste, act in product((None, 1, 2), (4, 5, 6), (False, True), (False, True)):
            with self.subTest(case=(owner, points, haste, act)):
                g = new_game(7)
                u = g.place_unit("W", 6, 3, 1)
                t = g.grid.get_tile(6, 3)
                t.player, t.health, t.regenerating = owner, points, True
                u.health, u.is_hasted, u.can_attack = 5, haste, act
                expected = seize(project(g, u, t))
                result = g.seize(u)
                self.assertEqual((project(g, u, t), result), expected)
