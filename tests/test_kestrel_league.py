from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import torch
from arena import REV
from bots.rl.kestrel_bot import KestrelBot
from bots.rl.kestrel_bot.league import League, category
from bots.rl.kestrel_bot.train import collect


class LeagueTests(unittest.TestCase):
    def test_finish_reward_telescopes_and_real_win_has_priority(self):
        from bots.rl.kestrel_bot.train import finish_reward
        for result,expected in [("win",2),("draw",-1),("loss",-2),("open",-1)]:
            path=[0.,.15,-.08,.15]
            total=sum(finish_reward("open",i,a,b)[0] for i,(a,b) in enumerate(zip(path,path[1:])))
            reward,done=finish_reward(result,8192,path[-1],.19)
            self.assertTrue(done)
            self.assertAlmostEqual(total+reward,expected)

    def test_finish_budget_no_double_count_or_bootstrap(self):
        from bots.rl.kestrel_bot.train import setup,potential
        from bots.rl.kestrel_bot.league_stats import summarize
        torch.set_num_threads(1)
        net=KestrelBot()
        g,_=setup(81,1,"self")
        carry={"game":(g,1,"self",None,net,8190)}
        with patch("bots.rl.kestrel_bot.train.check"):
            _,a=collect(net,net,1,1,carry,finish_reward_v1=True)
            self.assertTrue(a["retained"])
            self.assertFalse(a["completed"])
            before=potential(g,1)
            batch,b=collect(net,net,1,1,carry,finish_reward_v1=True)
        self.assertAlmostEqual(batch[-1].item(),-1-before,places=5)
        self.assertFalse(b["retained"])
        self.assertFalse(b["cut"])
        self.assertEqual(b["completed"][0]["reason"],"training_budget")
        self.assertEqual(summarize([dict(b,archive="a")])["groups"]["standard"],{"open":1})

    def test_stratified_cycle(self):
        from random import Random
        league=League.__new__(League)
        league.stratified=True
        league.anchor=None
        league.starts=0
        league.history=["old"]
        league.load=lambda path:path
        league.champion="champion"
        league.recent="latest"
        rng=Random(22)
        for _ in range(2):
            games=[league.choose(rng) for _ in range(10)]
            self.assertEqual(Counter(g for _,_,g in games),
                             dict(recovery=3,recent=2,history=2,champion=2,baseline=1))
            self.assertEqual([n for n,_,g in games if g=="recovery"],
                             ["RandomBot","SimpleBot","MediumBot"])
        league.anchor="strong"
        games=[league.choose(rng) for _ in range(10)]
        self.assertEqual(games[1],("self","strong","anchor"))
        self.assertEqual(Counter(g for _,_,g in games),
                         dict(recovery=3,recent=2,history=1,anchor=1,champion=2,baseline=1))

    def test_anchor_only_replaces_one_recent_slot(self):
        from unittest.mock import Mock
        league=League.__new__(League)
        league.stratified=False
        league.anchor=object()
        league.recent=object()
        rng=Mock()
        rng.randrange.side_effect=[3,2,3]
        self.assertEqual(league.choose(rng),("self",league.anchor,"anchor"))
        self.assertEqual(league.choose(rng),("self",league.recent,"recent"))
        league.anchor=None
        self.assertEqual(league.choose(rng),("self",league.recent,"recent"))

    def test_pool(self):
        self.assertEqual(Counter(map(category,range(10))),
                         dict(recent=4,history=3,champion=2,baseline=1))

    def test_archive_and_carry(self):
        torch.set_num_threads(1)
        with TemporaryDirectory() as d:
            root=Path(d)
            net=KestrelBot()
            for i in (1,2,3):
                torch.save(dict(model=net.state_dict(),steps=i,rev=REV),root/f"step{i}.pt")
            league=League(root,net,"step1.pt")
            league.recent=league.load(root/"step3.pt")
            path=root/league.save(net,4,4)
            with self.assertRaises(FileExistsError):
                league.save(net,4,4)
            self.assertIsNotNone(league.load(path))
            self.assertNotEqual(League(root,net,"step1.pt").run,league.run)
            carry={}
            with patch("bots.rl.kestrel_bot.train.check"),patch.object(
                    league,"choose",return_value=("self",league.recent,"recent")) as choose:
                collect(net,None,2,1,carry,league=league)
                league.recent=league.champion
                _,stats=collect(net,None,3,1,carry,league=league)
                self.assertEqual(choose.call_count,1)
                self.assertEqual(stats["version"],"step3.pt")
                self.assertTrue(stats["continued"])
                self.assertFalse(stats["practice_pending"])

class LeagueStatsTests(unittest.TestCase):
    def test_history_bands_ignore_champion_and_active_tail(self):
        from bots.rl.kestrel_bot.league_stats import summarize
        row=dict(archive="a",cut=True,retained=False,age=8192,continuation_limit=8192,
                 group="history",version="league/x/step4000000.pt",
                 completed=[dict(group=g,version="step3999999.pt",finish=False,result="loss")
                            for g in ("champion","history")])
        self.assertEqual(summarize([row,dict(row,completed=[],retained=True)])["history_by_million_steps"],
                         {"3M":{"loss":1},"4M":{"open":1}})

    def test_direct_terminal_credit_stops_at_batch_boundary(self):
        from bots.rl.kestrel_bot.league_stats import credit_stats
        rows=[dict(archive="a",group="anchor",cut=True,completed=[],segment=dict(steps=512)),
              dict(archive="b",group="recent",cut=True,segment=dict(steps=412),
                   completed=[dict(group="anchor",result="loss",segment=dict(steps=100))])]
        c=credit_stats(rows)
        self.assertEqual(c["stats"]["bootstrap_only_updates"],1)
        self.assertEqual(c["stats"]["terminal_segment_steps"],100)
        self.assertEqual(c["steps_by_group"],dict(anchor=612,recent=412))

    def test_multiple_leading_segments_count_one_game(self):
        from bots.rl.kestrel_bot.league_stats import summarize
        rows=[dict(archive="league/run/a",continued=i>0,update=i,cut=False,
                   completed=[],position=dict(hp=[30,10],units=[3,1]),
                   segment=dict(attack=3)) for i in range(7)]
        rows[-1].update(completed=[dict(group="history",version="old",finish=False,
                                      result="win",segment=dict(attack=1))],
                        cut=True,retained=False,age=1,continuation_limit=1,
                        group="recent",version="new")
        self.assertEqual(summarize(rows)["lead_segments_by_outcome"],
                         {"win":dict(attack=4,segments=2,games=1)})

    def test_last_opponent_does_not_replace_finished_opponent(self):
        from bots.rl.kestrel_bot.league_stats import summarize
        row=dict(archive="league/run/step.pt",group="recent",version="new",
                 cut=True,retained=False,age=4096,continuation_limit=4096,
                 completed=[dict(group="history",version="old",finish=False,result="loss")])
        self.assertEqual(summarize([row])["versions"],{"old":{"loss":1},"new":{"open":1}})
        row.update(retained=True,completed=[])
        self.assertEqual(summarize([row])["versions"],{})
        self.assertEqual(summarize([row])["retained_tail"]["version"],"new")
        self.assertIsNone(summarize([row,dict(row,retained=False)])["retained_tail"])

class MatrixTests(unittest.TestCase):
    def test_swapped_seats_and_duplicate_results(self):
        from bots.rl.kestrel_bot.matrix import matrix
        r=dict(candidate="a",reference="b",board="valley",limit=4096,first=1,pairs=1,
               games=[dict(seed=1,seat=1,result="win"),dict(seed=1,seat=2,result="open")])
        scores=matrix([r,r,dict(r,limit=8192)])
        self.assertEqual(scores["a","b"],dict(win=1,open=1))
        self.assertEqual(scores["b","a"],dict(loss=1,open=1))
        with self.assertRaises(ValueError):
            matrix([dict(r,games=r["games"][:1])])

class RoundBudgetTests(unittest.TestCase):
    def test_nearest_enemy_may_change_during_move(self):
        from bots.rl.kestrel_bot.evaluate import approach
        board=torch.zeros(42,15,15)
        board[20,0,1]=1
        self.assertIsNone(approach(board,1,2))
        board[20,0,0]=board[20,0,5]=-1
        self.assertEqual(approach(board,1,3),-1)
        self.assertEqual(approach(board,3,4),1)
        self.assertEqual(approach(board,2,3),0)

    def test_both_seats_get_one_turn(self):
        import torch
        from bots.rl.kestrel_bot import KestrelBot
        from bots.rl.kestrel_bot.evaluate import match
        torch.set_num_threads(1)
        for seat in (1,2):
            r=match(KestrelBot(),"SimpleBot",54001,seat,100,round_limit=1)
            self.assertEqual((r["stop"],r["result"],r["completed_rounds"]),("rounds","open",1))
            self.assertEqual(r["taken"]["end_turn"],1)
            self.assertEqual(r["position"]["rounds"],r["completed_rounds"])
            self.assertEqual(r["potential_samples"][0]["step"],0)
            self.assertEqual(len(r["potential_samples"][0]["features"]),4)

class LongLeagueTests(unittest.TestCase):
    def test_long_self_play_is_not_a_draw(self):
        import torch
        from bots.rl.kestrel_bot import KestrelBot
        from bots.rl.kestrel_bot.train import collect,setup
        from bots.rl.kestrel_bot.duel import duel
        torch.set_num_threads(1)
        net=KestrelBot()
        game,_=setup(81,1,"self")
        carry={"game":(game,1,"self",None,net,4095)}
        with patch("bots.rl.kestrel_bot.train.check"):
            _,a=collect(net,net,1,1,carry,long_duels=True)
            self.assertTrue(a["retained"])
            carry["game"]=(*carry["game"][:-1],8191)
            _,b=collect(net,net,3,1,carry,long_duels=True)
            self.assertFalse(b["retained"])
            self.assertFalse(b["outcomes"])
        with patch("bots.rl.kestrel_bot.duel.check"):
            row=duel(net,net,81,2,8192,"valley",1)
        self.assertEqual((row["result"],row["stop"],row["position"]["rounds"]),("open","rounds",1))
        self.assertTrue(all(row["moves"]))

class ExtendedLeagueStatsTests(unittest.TestCase):
    def test_extended_outcomes_exclude_old_batch_overhang(self):
        from bots.rl.kestrel_bot.league_stats import summarize
        row=dict(archive="league/test/sample.pt",group="recent",version="b",
                 cut=True,retained=False,age=8192,continuation_limit=8192,
                 completed=[dict(group="recent",version="a",finish=False,result="win",
                                 age=age,seat=2) for age in (4607,4608)])
        result=summarize([row])
        self.assertEqual(result["seats"]["recent"],{"2:win":2,"unknown:open":1})
        self.assertEqual(result["beyond_old_budget"]["recent"],{"win":1,"open":1})

class LeadTests(unittest.TestCase):
    def test_lead_requires_both_metrics_and_same_game(self):
        from bots.rl.kestrel_bot.league_stats import summarize
        rows=[dict(update=i,continued=True,archive="a",group="history",version="v",
                   cut=True,retained=i<5,age=i*512,continuation_limit=2560,
                   position=dict(units=[20,5],hp=[200,80]),completed=[]) for i in range(1,6)]
        self.assertEqual(summarize(rows)["open_lead"],{"own":1})
        rows[1]["position"]["hp"]=[80,80]
        self.assertEqual(summarize(rows)["open_lead"],{"neither":1})
        rows[2]["continued"]=False
        self.assertEqual(summarize(rows)["open_lead"],{"insufficient":1})

class ActionStatsTests(unittest.TestCase):
    def test_attack_declined_only_on_turn_end(self):
        from bots.rl.kestrel_bot.train import action_stats,KINDS
        import torch
        def sample(names):
            edges=torch.tensor([[KINDS.index(k)] for k in names])
            return (None,None,edges),0,None,None
        rows=[sample(["move","attack"]),sample(["attack","attack"]),
              sample(["end_turn","attack"]),sample(["end_turn"])]
        self.assertEqual(action_stats(rows),dict(steps=4,move=1,attack=1,
            end_turn=2,attack_available=3,end_with_attack=1))

class SegmentTests(unittest.TestCase):
    def test_new_match_does_not_inherit_previous_lead(self):
        from bots.rl.kestrel_bot.league_stats import summarize
        rows=[dict(update=i,continued=True,archive="a",group="recent",version="v",
                   cut=True,retained=True,position=dict(units=[20,5],hp=[200,80]),
                   completed=[],segment=dict(steps=512)) for i in range(7)]
        rows[5]["completed"]=[dict(group="recent",version="v",result="win",
                                    finish=False,segment=dict(steps=7,attack=2))]
        self.assertEqual(summarize(rows)["actions_after_lead"],
                         {"own":dict(steps=7,attack=2,segments=1)})
