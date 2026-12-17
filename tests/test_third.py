import unittest
from decision_space.third import restore, start, choices, STOP, LIMIT


class ThirdTurn(unittest.TestCase):
    def test_restored_red_has_same_choices(self):
        g = start()
        def play(kind, dst=None):
            nonlocal g
            e = next(a for a in choices(g) if a.kind == kind and a.dst == dst
                     and (kind != "create_unit" or a.unit == "W"))
            g = e.apply(g)
        for dst in [(2, 1), (13, 12)]:
            play("create_unit", dst)
            play("end_turn")
        for dst in [(2, 2), (13, 11)]:
            play("move", dst)
            play("end_turn")
        local = start()
        for _ in range(4):
            local.end_turn()
        restore(local, [u for u in g.units if u.player == 1])
        self.assertEqual(local.player_gold[1], g.player_gold[1])
        self.assertEqual(choices(local), choices(g))
        self.assertEqual(local._next_unit_id, 1)
        self.assertEqual(g.turn_number, 2)

    def test_headroom(self):
        self.assertLess(STOP, LIMIT)
        self.assertLessEqual(LIMIT, 200_000_000)
