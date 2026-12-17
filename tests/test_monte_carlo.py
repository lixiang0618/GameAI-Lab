import unittest
from unittest.mock import patch
from bots.search.monte_carlo_bot import MonteCarloBot, actions
from decision_space.tree import Edge, start


class TestFlatMC(unittest.TestCase):
    def test_real_search_isolated_and_turn(self):
        g = start()
        before = g.to_dict(), g.rng.getstate()
        bot = MonteCarloBot(g, 1, samples=1)
        best = bot.choose_action()
        self.assertEqual(len(bot.report), 7)
        self.assertEqual((g.to_dict(),g.rng.getstate()),before)
        self.assertEqual(bot.report[best]["win"],1)
        bot.take_turn()
        self.assertEqual(g.current_player,2)
        self.assertEqual(len(g.units),1)
        self.assertEqual(g.units[0].type,best.unit)

    def test_no_terminal_no_fake_draw(self):
        b = MonteCarloBot(start(),1,samples=1,budget=1)
        with self.assertRaisesRegex(RuntimeError,"No terminal"):
            b.choose_action()
        self.assertTrue(all(c=={"unfinished":1} for c in b.report.values()))

    def test_chance_is_not_a_choice(self):
        edges = [Edge("attack",(0,0),(1,0),"R",evade=v,probability=0.5)
                 for v in (True,False)]
        with patch("bots.search.monte_carlo_bot.choices",return_value=edges):
            self.assertEqual(actions(start()),[Edge("attack",(0,0),(1,0),"R")])

    def test_second_seat(self):
        g = start()
        g.end_turn()
        bot = MonteCarloBot(g,2,samples=1)
        with patch.object(bot,"rollout",side_effect=lambda e,s: "win" if e.kind=="end_turn" else "loss"):
            self.assertEqual(bot.choose_action().kind,"end_turn")

    def test_ceiling_keeps_first_tie_and_skips_later_rollouts(self):
        bot = MonteCarloBot(start(), 1, samples=2)
        with patch.object(bot, "rollout", side_effect=lambda a,s: "loss" if a.unit=="W" else "win") as roll:
            expected = bot.choose_action()
            self.assertEqual(roll.call_count,14)
            roll.reset_mock()
            self.assertEqual(bot.choose_action(stop_at_ceiling=True),expected)
            self.assertEqual(roll.call_count,4)
