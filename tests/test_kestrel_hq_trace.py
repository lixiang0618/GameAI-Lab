from types import SimpleNamespace
import unittest
import torch
from bots.rl.kestrel_bot.hq_trace import HQTrace, KINDS, TERRAIN


class HQTraceTest(unittest.TestCase):
    def test_records_only_attacks_on_occupied_home(self):
        board = torch.zeros((42, 15, 15))
        board[TERRAIN.index("h"), 1, 13] = 1
        board[9, 1, 13] = 1
        board[10, 1, 13] = .5
        attack = KINDS.index("attack")
        edges = torch.tensor([[attack, 8, 27, 28], [attack, 8, 27, 26]])
        game = SimpleNamespace(turn_number=7, slot=0)
        trace = HQTrace(SimpleNamespace(act=lambda g: ((board, None, edges), g.slot, 0, 0)))
        trace.act(game)
        self.assertFalse(trace.turns)
        board[20, 1, 13] = -1
        trace.act(game)
        game.slot = 1
        self.assertEqual(trace.act(game)[1], 1)
        self.assertEqual(trace.turns[7], dict(initial_hp=.5, offered=2, attacks=1, actions=2))
        game.turn_number = 8
        edges[0, 3] = 26
        trace.act(game)
        self.assertEqual(trace.turns[8]["offered"], 0)
