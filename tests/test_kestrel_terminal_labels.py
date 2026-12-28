import unittest
from bots.rl.kestrel_bot import train, KINDS
from bots.rl.kestrel_bot.terminal_labels import label


class TerminalLabelTest(unittest.TestCase):
    def test_capture_boundary_and_isolation(self):
        for seat in (1, 2):
            g, _ = train.setup(2100500+seat, seat, "K")
            g.current_player = seat
            self.assertIsNone(label(g))
            x = 13 if seat == 1 else 1
            g.place_unit("W", x, x, seat)
            unit = g.get_unit_at_position(x, x)
            unit.can_attack = True
            tile = g.grid.get_tile(x, x)
            for extra in (1, 0):
                tile.health = unit.health + extra
                result = label(g)
                self.assertIsNotNone(result)
                self.assertEqual(result["win"], extra == 0)
                self.assertEqual(result["state"][2][result["index"], 0].item(), KINDS.index("seize"))
                self.assertEqual((tile.health, tile.player, g.game_over), (unit.health+extra, 3-seat, False))
