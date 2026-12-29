"""Remote unit tests for backup, terminal resolution and engine isolation."""
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch
import torch
from . import MerlinBot, Node, backup, encode
from bots.rl.kestrel_bot.speed_trial import ROOT, load, train


class MerlinTests(TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.net = load(ROOT+"step3241984.pt")[0]

    def setUp(self):
        self.g,_ = train.setup(115800,1,"self")

    def test_backup(self):
        path = [(SimpleNamespace(player=p,n=[0],w=[0.]),0) for p in (1,1,2,2,1)]
        backup(path,2,.25)
        self.assertEqual([n.w[0] for n,_ in path],[-.25,-.25,.25,.25,-.25])

    @torch.inference_mode()
    def test_terminal(self):
        for winner,expected in ((1,1),(2,-1),(None,0)):
            root = Node(self.net,self.g)
            def finish(g,edge):
                g.game_over = True
                g.winner = winner
            with patch("bots.search.merlin_bot.play",finish):
                MerlinBot(self.net,4).search(self.g,root)
            self.assertEqual(sum(root.w),8*expected)
            self.assertFalse(self.g.game_over)

    @torch.inference_mode()
    def test_attack_copy(self):
        torch.manual_seed(42)
        for _ in range(600):
            root = Node(self.net,self.g)
            if any(e.kind == "attack" for e in root.edges):
                break
            self.net.act(self.g)
        else:
            self.fail("no attack fixture")
        state,edges = encode(self.g)
        rng = self.g.rng.getstate()
        visits = MerlinBot(self.net,7).search(self.g,root)
        after,options = encode(self.g)
        self.assertEqual(edges,options)
        self.assertEqual(rng,self.g.rng.getstate())
        self.assertTrue(all(torch.equal(x,y) for x,y in zip(state,after)))
        self.assertEqual(sum(visits),8)
