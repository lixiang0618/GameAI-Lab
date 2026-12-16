"""Regression probes against the unmodified, pinned engine."""
import unittest

import numpy as np
from arena import GameState, new_game


class RuleProbes(unittest.TestCase):
    def test_empty_opening_and_first_income(self):
        g = new_game(7, 1)
        self.assertEqual(g.player_gold, {1:250, 2:250})
        g.end_turn()
        self.assertFalse(g.game_over)
        self.assertEqual(g.player_gold[2], 500)
        g.end_turn()
        self.assertEqual((g.winner, g.end_reason, g.player_gold[1]), (None, "max_turns_draw", 250))

    def test_last_unit_despite_owned_building(self):
        g = new_game(7)
        a = g.place_unit("W", 2, 2, 1)
        b = g.place_unit("C", 3, 2, 2)
        b.health = 1
        g.attack(a, b)
        self.assertEqual(g.grid.get_tile(5, 3).player, 2)
        self.assertEqual((g.winner, g.end_reason), (1, "elimination"))

    def test_spawn_vacated_twice(self):
        g = new_game(7)
        g.player_gold[1] = 1000
        s = g.place_unit("S", 1, 2, 1)
        w = g.create_unit("W", 1, 1)
        self.assertFalse(w.can_move or w.can_attack)
        self.assertTrue(g.haste(s, w))
        self.assertTrue(g.move_unit(w, 2, 1))
        self.assertIsNotNone(g.create_unit("W", 1, 1))
        self.assertEqual(g.player_gold[1], 600)

    def test_defence_counter_and_action_cost(self):
        g = new_game(7)
        a = g.place_unit("W", 1, 2, 1)
        b = g.place_unit("W", 3, 2, 2)
        self.assertTrue(g.move_unit(a, 2, 2))
        result = g.attack(a, b)
        self.assertEqual((result["damage"], result["counter_damage"]), (7, 5))
        self.assertFalse(a.can_move or a.can_attack)

    def test_all_units_can_seize_and_vacancy_resets(self):
        for kind in new_game(7).unit_data:
            with self.subTest(kind=kind):
                g = new_game(7)
                u = g.place_unit(kind, 6, 3, 1)
                tile = g.grid.get_tile(6, 3)
                g.seize(u)
                self.assertEqual(tile.health, 50-u.health)
                g.end_turn()
                g.end_turn()
                self.assertTrue(g.move_unit(u, 6, 2))
                self.assertLess(tile.health, 50)
                g.end_turn()
                self.assertEqual(tile.health, 50)

    def test_cap_is_per_player(self):
        board = np.full((8, 8), "p", dtype=object)
        board[0, :2] = ["h_1", "b_1"]
        board[7, 6:] = ["b_2", "h_2"]
        g = GameState(board, num_players=2, seed=7)
        for i in range(2, 52):
            g.place_unit("W", i % 8, i // 8, 1)
        self.assertEqual(g.get_create_actions(), [])
        g.end_turn()
        self.assertTrue(g.get_create_actions())
