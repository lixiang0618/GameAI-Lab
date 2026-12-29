"""Unit tests of sampled turn search, signs and terminal targets."""
from collections import Counter
from random import Random
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch
import torch
from . import Node,search,turn,encode
from .game import PARENT,load,train


class SearchTests(TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.net,_ = load(PARENT)

    @torch.no_grad()
    def test_search_isolated_and_reproducible(self):
        g,_ = train.setup(115900,1,"self")
        rng = g.rng.getstate()
        a,edges = encode(g)
        stats = Counter()
        plan = search(self.net,g,Random(7),stats)
        self.assertEqual(plan,search(self.net,g,Random(7),Counter()))
        self.assertEqual(rng,g.rng.getstate())
        b,other = encode(g)
        self.assertEqual(edges,other)
        self.assertTrue(all(torch.equal(x,y) for x,y in zip(a,b)))
        self.assertEqual(stats["replies"],3)
        self.assertGreater(turn(self.net,g,plan),0)
        self.assertEqual(g.current_player,2)

    @torch.no_grad()
    def test_best_turn_can_be_either_slot(self):
        for best in (0,1):
            g,_ = train.setup(115900,1,"self")
            rng = Random(1)
            root = Node(g,self.net,rng)
            def finish(net,sim,seed):
                sim.game_over = True
                sim.winner = 1 if seed==root.seeds[best] else 2
            with patch("bots.rl.rook_zero_bot.turn",finish):
                for _ in range(5):
                    root.visit(g,self.net,rng,Counter())
            self.assertGreater(root.n[best],root.n[1-best])

    def test_terminal_sign(self):
        for p in (1,2):
            for winner in (1,2,None):
                g = SimpleNamespace(current_player=p,units=[],game_over=True,winner=winner)
                leaf = Node(g,None,Random(1))
                self.assertEqual(leaf.v,0 if winner is None else 1 if p==winner else -1)
