import unittest
import torch
from bots.rl.kestrel_bot import encode
from bots.rl.kestrel_bot.reflect_eval import reflect, undo_clockwise
from bots.rl.kestrel_bot.evaluate import BOARDS
from bots.rl.kestrel_bot.train import setup, MIRROR, VALLEY


class ReflectionTests(unittest.TestCase):
    def test_rollout_and_bootstrap_share_orientation(self):
        from bots.rl.kestrel_bot import KestrelBot
        from bots.rl.kestrel_bot.train import collect
        from unittest.mock import Mock
        policy = KestrelBot()
        game, enemy = setup(23, 1, "K", MIRROR)
        carry = dict(game=(game, 1, "K", enemy, None, 0), board="mirror")
        transform = Mock(side_effect=reflect)
        batch, stats = collect(policy, None, 1, 2, carry=carry, mirror_transform=transform)
        self.assertEqual(stats["board_steps"], {"mirror": 2})
        self.assertEqual(transform.call_count, 3)
        with torch.no_grad():
            dist, _ = policy(batch[0])
            torch.testing.assert_close(dist.log_prob(batch[1]), batch[2])

    def test_rotated_map_and_legal_edges(self):
        for seat in (1, 2):
            original, rotated = [setup(23, seat, "self", b)[0] for b in (VALLEY, BOARDS["rotate"])]
            for game, x, y in ((original, 4, 3), (rotated, 11, 4)):
                game.place_unit("W", x, y, seat)
                game.current_player = seat
            expected = encode(original)[0]
            actual = undo_clockwise(encode(rotated)[0])
            torch.testing.assert_close(actual[0], expected[0])
            torch.testing.assert_close(actual[1], expected[1])
            self.assertEqual(sorted(actual[2].tolist()), sorted(expected[2].tolist()))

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
