import unittest
import torch
from bots.rl.kestrel_bot import KestrelBot, encode, KINDS
from bots.rl.kestrel_bot.train import gae, setup, respond, optimize, collect, outcome


class KestrelTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(83)

    def test_long_credit_stops_at_terminal(self):
        rewards=[0.]*100+[2.,-2.]
        ends=[False]*100+[True,True]
        short,long=[gae(rewards,[0.]*102,ends,7.,lam=l) for l in (.98,.995)]
        self.assertGreater(long[0],4*short[0])
        self.assertAlmostEqual(long[0].item(),2*(.999*.995)**100,places=5)
        self.assertEqual(long[-2:].tolist(),[2.,-2.])

    def test_padding_and_viewpoint(self):
        g,enemy=setup(17,1,"MediumBot")
        a,opts=encode(g)
        self.assertEqual(len(opts),7)
        self.assertEqual(a[0].shape,(42,15,15))
        g.end_turn()
        b,blue=encode(g)
        self.assertEqual(b[0][9,1,1],1)
        self.assertGreater(len(blue),7)
        dist,v=KestrelBot()([a,b])
        self.assertEqual(dist.probs[0,7:].sum(),0)
        self.assertEqual(a[2][-1,0],KINDS.index("end_turn"))
        self.assertEqual(v.shape,(2,))

    def test_returns(self):
        adv=gae([0.,2.,0.],[0.,0.,0.],[False,True,False],1.,gamma=.5,lam=1.)
        self.assertEqual(adv.tolist(),[1.,2.,.5])

    @unittest.skipUnless(torch.cuda.is_available(),"optimizer requires remote CUDA")
    def test_optimizer(self):
        from copy import deepcopy
        sampler=KestrelBot()
        net=deepcopy(sampler).cuda()
        opt=torch.optim.Adam(net.parameters())
        before=net.critic.weight.detach().clone()
        from unittest.mock import patch
        with patch("bots.rl.kestrel_bot.train.check"):
            data,_=collect(sampler,None,1,32)
        self.assertTrue(torch.isfinite(torch.tensor(optimize(net,opt,data))))
        self.assertFalse(torch.equal(before,net.critic.weight))

    def test_self_play(self):
        g,_=setup(44,2,"self")
        respond(g,2,None,KestrelBot())
        self.assertEqual(g.current_player,2)
        self.assertEqual(outcome(g,2),"open")

    def test_carry_across_updates(self):
        from unittest.mock import patch
        net=KestrelBot()
        carry={}
        with patch("bots.rl.kestrel_bot.train.check"):
            _,a=collect(net,None,0,3,carry)
            game=carry["game"][0]
            _,b=collect(net,None,1,3,carry)
            self.assertTrue(a["retained"] and b["continued"])
            self.assertIs(game,carry["game"][0])
            self.assertEqual(b["age"],6)
            carry["game"]=(*carry["game"][:-1],4095)
            _,c=collect(net,None,3,1,carry)
            self.assertFalse(c["retained"])
            self.assertEqual(c["cut"],1)
            self.assertEqual(c["outcomes"],{})

    def test_practice_waits_for_active_game(self):
        net=KestrelBot()
        carry={}
        with torch.no_grad():
            collect(net,None,1,2,carry)
            game=carry["game"][0]
            _,row=collect(net,None,2,2,carry)
            self.assertTrue(row["continued"] and row["practice_pending"])
            self.assertIs(game,carry["game"][0])
            self.assertEqual(row["age"],4)
            carry.pop("game")
            _,row=collect(net,None,3,1,carry)
            self.assertFalse(row["practice_pending"])
            self.assertIn("finish:MediumBot",row["opponents"])

    def test_coverage_counts_completed_turns_only(self):
        from bots.rl.kestrel_bot.evaluate import TurnCoverage
        c=TurnCoverage()
        c.record({"move","seize"},"move",False)
        c.record({"move","seize"},"seize",False)
        c.record({"end_turn","seize"},"end_turn",True)
        c.record({"end_turn","seize"},"end_turn",True)
        c.record({"seize"},"seize",False)
        self.assertEqual(c.offered["seize"],2)
        self.assertEqual(c.taken["seize"],1)
        self.assertEqual(c.offered["move"],1)

    def test_capture_viewpoint(self):
        from bots.rl.kestrel_bot.evaluate import captured_tile
        g,_=setup(19,1,"MediumBot")
        tile=g.grid.get_tile(3,4)
        tile.player=2
        self.assertEqual(captured_tile(g,2,224-63),tile.type)
        self.assertIsNone(captured_tile(g,1,63))

    def test_selective_continuation(self):
        from bots.rl.kestrel_bot.train import continuation_limit
        self.assertEqual(continuation_limit("K",False),4096)
        self.assertEqual(continuation_limit("self",True),8192)
        self.assertEqual(continuation_limit("AdvancedBot",True),8192)
        net=KestrelBot()
        with torch.no_grad():
            game,enemy=setup(27,1,"K")
            carry={"game":(game,1,"K",enemy,None,4095)}
            _,row=collect(net,None,1,1,carry,long_duels=True)
            self.assertTrue(row["retained"])
            carry["game"]=(*carry["game"][:-1],8191)
            _,row=collect(net,None,3,1,carry,long_duels=True)
            self.assertFalse(row["retained"])
            self.assertFalse(row["outcomes"])

    def test_mixed_board_carry(self):
        net=KestrelBot()
        seen=set()
        with torch.no_grad():
            for u in range(0,40,4):
                carry={}
                _,a=collect(net,None,u,2,carry,mix_maps=True)
                _,b=collect(net,None,u+1,2,carry,mix_maps=True)
                self.assertEqual(a["board_steps"],b["board_steps"])
                seen.update(a["board_steps"])
                game=carry["game"][0]
                x=13 if "mirror" in a["board_steps"] else 1
                self.assertEqual(game.grid.get_tile(x,1).type,"h")
        self.assertEqual(seen,{"valley","mirror"})

    def test_checkpoint_schedule(self):
        from bots.rl.kestrel_bot.train import checkpoint_due
        for total in range(1,25):
            for interval in (1,4,8):
                saves=[i for i in range(1,total+1) if checkpoint_due(i,total,interval)]
                self.assertEqual((saves[0],saves[-1]),(1,total))
                self.assertTrue(all(b-a<=interval for a,b in zip(saves,saves[1:])))

    def test_forward_symmetry(self):
        from bots.rl.kestrel_bot.evaluate import BOARDS
        board=BOARDS["forward"]
        self.assertCountEqual(sum(board,[]),sum(BOARDS["valley"],[]))
        self.assertEqual(board[2][5],"b_1")
        self.assertEqual(board[5][3],"b_1")
        self.assertEqual(BOARDS["valley"][1][2],"b_1")
        for y,row in enumerate(board):
            for x,tile in enumerate(row):
                self.assertEqual(tile.split("_")[0],board[14-y][14-x].split("_")[0])
        self.assertEqual(board[12][9],"b_2")
        self.assertEqual(board[9][11],"b_2")

    def test_variant_boards(self):
        from bots.rl.kestrel_bot.evaluate import BOARDS
        self.assertNotEqual(BOARDS["rotate"],BOARDS["mirror"])
        for y,row in enumerate(BOARDS["valley"]):
            for x,tile in enumerate(row):
                self.assertEqual(BOARDS["rotate"][x][14-y],tile)
        self.assertNotEqual(BOARDS["mirror"],BOARDS["valley"])
        self.assertNotIn("w",sum(BOARDS["open"],[]))
        self.assertIn("w",sum(BOARDS["valley"],[]))
        for board in BOARDS.values():
            for seat in (1,2):
                g,enemy=setup(33,seat,"MediumBot",board)
                respond(g,seat,enemy)
                state,options=encode(g)
                self.assertEqual(tuple(state[0].shape),(42,15,15))
                self.assertGreater(len(options),1)

    def test_gate_thresholds(self):
        from bots.rl.kestrel_bot.evaluate import gate_passed
        rows=[dict(opponent=n,seed=2001+i//2,seat=1+i%2,
                   result="win" if i<14 else "open" if i==14 else "loss")
              for n in ("AdvancedBot","MasterBot","K","B") for i in range(20)]
        self.assertTrue(gate_passed(rows,2001))
        rows[15]["result"]="open"
        self.assertFalse(gate_passed(rows,2001))
        for i in (14,15,16):
            rows[i]["result"]="win"
            rows[i+6]["result"]="loss"
        self.assertFalse(gate_passed(rows,2001))
        with self.assertRaises(ValueError):
            gate_passed(rows[:-1]+rows[:1],2001)

    def test_candidate_count_correction(self):
        g,_=setup(19,1,"MediumBot")
        state,_=encode(g)
        net=KestrelBot(count_power=1.)
        for p in net.parameters():
            p.data.zero_()
        dist,_=net([state])
        self.assertAlmostEqual(dist.probs[0,-1].item(),0.5,places=5)
        net.count_power=0.
        raw,_=net([state])
        self.assertAlmostEqual(raw.probs[0,-1].item(),1/7,places=5)
