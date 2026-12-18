import unittest
import torch
from bots.rl.kestrel_bot import encode
from bots.rl.kestrel_bot.reflect_eval import reflect
from bots.rl.kestrel_bot.train import setup, MIRROR, VALLEY


class ReflectionTests(unittest.TestCase):
    def test_real_board_and_legal_edges(self):
        for seat in (1, 2):
            games = [setup(23, seat, "self", b)[0] for b in (VALLEY, MIRROR)]
            for game, x in zip(games, (4, 10)):
                game.place_unit("W", x, 3, 1)
                game.current_player = seat
            native, mirrored = [encode(g)[0] for g in games]
            saved = tuple(t.clone() for t in mirrored)
            actual = reflect(mirrored)
            torch.testing.assert_close(actual[0], native[0])
            torch.testing.assert_close(actual[1], native[1])
            self.assertEqual(sorted(actual[2].tolist()), sorted(native[2].tolist()))
            for a, b, c in zip(saved, mirrored, reflect(actual)):
                torch.testing.assert_close(a, b)
                torch.testing.assert_close(a, c)

    def test_special_coordinates(self):
        board = torch.zeros((42, 15, 15))
        edges = torch.tensor([[1, 2, 0, 224], [0, 8, 225, 14], [10, 8, -1, 225]])
        self.assertEqual(reflect((board, None, edges))[2].tolist(),
                         [[1, 2, 14, 210], [0, 8, 225, 0], [10, 8, -1, 225]])
