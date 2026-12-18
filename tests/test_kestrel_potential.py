import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import torch
from arena import REV
from bots.rl.kestrel_bot import KestrelBot
from bots.rl.kestrel_bot.train import setup, collect, finish_reward
from bots.rl.kestrel_bot.potentials import NAMES, features, manual, relative, Shaper
from bots.rl.kestrel_bot.potential_fit import OutcomeNet, arrays


class PotentialTests(unittest.TestCase):
    def test_win_only_tempo(self):
        self.assertEqual(Shaper("tempo_v1")(None,1),0.)
        for age in (1,4096,8192):
            for result in ("loss","draw","open"):
                self.assertEqual(finish_reward(result,age,0.,0.,tempo=True),
                                 finish_reward(result,age,0.,0.))
            self.assertEqual(finish_reward("win",age,0.,0.),(2.,True))
        self.assertEqual(finish_reward("win",4096,0.,0.,tempo=True),(2.25,True))
        self.assertEqual(finish_reward("win",8192,0.,0.,tempo=True),(2.,True))

    def test_shared_scale_and_swap(self):
        self.assertEqual(relative(0,0),0)
        self.assertAlmostEqual(relative(900,600,400),300/1900)
        g,_=setup(91,1,"self")
        self.assertEqual(manual(features(g,1)),0.)
        w=g.place_unit("W",2,1,1)
        w.health=9
        self.assertAlmostEqual(features(g,1)[0],120/520)
        g.player_gold[2]=10000
        v=features(g,1)
        self.assertEqual(v,tuple(-x for x in features(g,2)))
        self.assertLessEqual(abs(manual(v)),1.)
        g.player_gold[2]*=2
        self.assertEqual(v,features(g,1))

    def test_hq_pressure_and_damage(self):
        g,_=setup(91,1,"self")
        x,y=next((x,y) for y in range(15) for x in range(15)
                 if (t:=g.grid.get_tile(x,y)).type=="h" and t.player==2)
        g.grid.get_tile(x,y).health=25
        self.assertAlmostEqual(features(g,1)[3],.35)
        g.place_unit("W",x,y,1)
        self.assertGreater(features(g,1)[3],.35)
        phi=Shaper("hq_v1")
        self.assertAlmostEqual(phi(g,1),.35*features(g,1)[3])
        self.assertAlmostEqual(phi(g,1),-phi(g,2))
        self.assertAlmostEqual(finish_reward("open",1,0.,phi(g,1))[0]+
                               finish_reward("open",8192,phi(g,1),0.)[0],-1.)

    def test_frozen_odd_model_and_rng(self):
        with TemporaryDirectory() as d:
            p=Path(d)/"test.pt"
            torch.save(dict(rev=REV,names=NAMES,model=OutcomeNet().state_dict()),p)
            state=torch.get_rng_state()
            model=Shaper("learned_v1",p)
            self.assertTrue(torch.equal(state,torch.get_rng_state()))
            self.assertTrue(all(not param.requires_grad for param in model.net.parameters()))
            self.assertEqual(model.net(torch.tensor([0.,0.,1.,0.])).item(),0.)
            g,_=setup(2,1,"self")
            g.place_unit("W",2,1,1)
            self.assertAlmostEqual(model(g,1),-model(g,2))
            self.assertLessEqual(abs(model(g,1)),.2)

    def test_exclude_open_and_equalize_games(self):
        frame=[0,0.,0.,0.,0.]
        x,y,w=arrays([dict(result=r,frames=[frame]*n)
                      for r,n in [(None,9),(1,4),(-1,2),(0,1)]],"cpu")
        self.assertEqual(len(x),7)
        for r in (-1,0,1):
            self.assertAlmostEqual(w[y==r].sum().item(),1.)

    def test_return_and_control_on_same_trajectory(self):
        torch.set_num_threads(1)
        net=KestrelBot()
        traces=[]
        with patch("bots.rl.kestrel_bot.train.check"):
            for mode in ("manual_v1","control_v1"):
                torch.manual_seed(81)
                carry={}
                batch,stats=collect(net,None,1,8,carry,finish_reward_v1=True,shaper=Shaper(mode))
                traces.append(batch[1])
                self.assertEqual(stats["reward_mode"],mode)
                self.assertEqual(stats["continuation_limit"],8192)
        self.assertTrue(torch.equal(*traces))
        self.assertEqual(stats["reward_nonzero"],0)
        for terminal,expected in (("win",2),("loss",-2),("open",-1)):
            path=[0.,.2,-.15,.1]
            total=sum(finish_reward("open",512*i,a,b)[0] for i,(a,b) in enumerate(zip(path,path[1:])))
            self.assertAlmostEqual(total+finish_reward(terminal,8192,path[-1],0.)[0],expected)
