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

    def test_equal_budget_and_random_ties(self):
        g = start()
        first = MonteCarloBot(g,1,samples=2)
        second = MonteCarloBot(g,1,samples=2)
        def result(a,s):
            return "win" if a.unit=="W" else "loss"
        with patch.object(first,"rollout",side_effect=result) as roll:
            picks = [first.choose_action() for _ in range(20)]
            self.assertEqual(roll.call_count,280)
            self.assertEqual(set(picks),{a for a in actions(g) if a.unit=="W"})
            self.assertTrue(all(sum(c.values())==2 for c in first.report.values()))
        with patch.object(second,"rollout",side_effect=result):
            self.assertEqual(picks,[second.choose_action() for _ in range(20)])

    def test_forced_action_also_sampled(self):
        b = MonteCarloBot(start(),1,samples=2)
        end = Edge("end_turn")
        with patch("bots.search.monte_carlo_bot.actions",return_value=[end]), \
             patch.object(b,"rollout",return_value="loss") as roll:
            self.assertEqual(b.choose_action(),end)
            self.assertEqual(roll.call_count,2)
