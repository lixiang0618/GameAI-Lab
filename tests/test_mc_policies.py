import json
import unittest

from bots.search.monte_carlo_bot.policy_search import HERE, shortlist, duel
from bots.search.monte_carlo_bot import search_copy
from demo import Match


class PolicyTests(unittest.TestCase):
    def test_viewer_copy_does_not_mutate_game(self):
        match = Match("MonteCarloBot", "MediumBot", 201, valley=True)
        sim = search_copy(match.game)
        sim.end_turn()
        self.assertEqual(match.game.current_player,1)
        self.assertFalse(match.frames)

    def test_viewer_reproduces_full_match(self):
        m = Match("MonteCarloBot","MediumBot",201,valley=True)
        for _ in range(1000):
            if m.game.game_over:
                break
            m.advance()
        self.assertEqual((m.game.winner,m.game.turn_number+1,len(m.game.action_history)),(1,17,245))
        self.assertEqual(m.bots[1].simulations,18)

    def test_fixed_matches_fast_mode(self):
        a = duel(302,2,focus=shortlist()[0])
        b = duel(302,2,portfolio=shortlist()[:1])
        for k in ("outcome","actions","reason","final_round","simulations"):
            self.assertEqual(a[k],b[k])

    def test_paired_results(self):
        for file,mode,opponent,seeds in [
            ("medium_eval.json","search","fixed",range(201,206)),
            ("offline_eval.json","fixed","mirror",range(301,311))]:
            rows=json.loads((HERE/file).read_text())
            self.assertEqual([(r[mode]["seed"],r[mode]["seat"]) for r in rows],
                             [(s,p) for s in seeds for p in (1,2)])
            for r in rows:
                for key in ("seed","seat"):
                    self.assertEqual(r[mode][key],r[opponent][key])
                self.assertIn(r[mode]["reason"],("elimination","hq_capture"))

    def test_transfer_pairs(self):
        rows = json.loads((HERE/"transfer_eval.json").read_text())
        expected = [(name,seed,seat) for name in ("AdvancedBot","MasterBot")
                    for seed in range(201,206) for seat in (1,2)]
        self.assertEqual([(r["opponent"],r["seed"],r["seat"]) for r in rows],expected)
        for r in rows:
            self.assertIn(r["reason"],("hq_capture","elimination","resign"))
            self.assertIn(r["outcome"], ("win","loss"))
            self.assertTrue(set(r["plans"]) <= set(shortlist()))
            self.assertEqual(r["simulations"] % 6,0)

    def test_ablation_pairs(self):
        rows = json.loads((HERE/"ablation_eval.json").read_text())
        online = json.loads((HERE/"transfer_eval.json").read_text())
        def key(r):
            return r["opponent"],r["seed"],r["seat"]
        for mode in (*shortlist(), "random"):
            group = [r for r in rows if r["mode"]==mode]
            self.assertEqual(list(map(key,group)),list(map(key,online)))
            for r in group:
                self.assertEqual(r["simulations"],0)
                if mode!="random":
                    self.assertEqual(set(r["plans"]),{mode})
                if r["outcome"]=="open":
                    self.assertGreater(r["actions"],20000)
                    self.assertIsNone(r["reason"])
                else:
                    self.assertIn(r["reason"],("elimination","hq_capture","resign"))
