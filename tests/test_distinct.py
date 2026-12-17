import unittest
from decision_space.distinct import Tokens, variants, signature
from decision_space.tree import start


class OpeningStateTests(unittest.TestCase):
    def test_self_buff(self):
        book = Tokens(2)
        i = book.recruit("S", (13,12))
        i = book.refresh(i)
        a, b = book.cast("attack_buff", i, i)
        self.assertEqual(a, b)
        g = start()
        g.end_turn()
        u = g.create_unit("S", 13, 12)
        g.end_turn()
        g.end_turn()
        self.assertTrue(g.attack_buff(u, u))
        self.assertEqual(signature(book.units[a]), signature(u))
        self.assertFalse(u.can_attack)

    def test_birth_order_and_quiet(self):
        # Red buys one unit in either round, blue buys in the first.
        self.assertEqual(variants((1, 2 | 4), (1, 4)), {("BR", 2), ("RB", 3)})
        # Both red histories lead to the same order with an active blue second turn.
        self.assertEqual(variants((1, 2 | 4), (1, 2)), {("RB", 1)})
        self.assertEqual(variants((0, 1), (0, 1)), {("", 4)})

    def test_different_origins_survive_until_refresh(self):
        book = Tokens(2)
        def move(src):
            return book.move(book.refresh(book.recruit("W", src)), (12,12))
        left, right = move((13,12)), move((12,13))
        self.assertNotEqual(left, right)
        self.assertEqual(book.refresh(left), book.refresh(right))
