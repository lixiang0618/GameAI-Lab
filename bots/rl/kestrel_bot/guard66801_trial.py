"""Measure legal HQ guard moves without changing the sampled decision."""
from . import KINDS
from .approach66701_trial import Approach, run


class Guard(Approach):
    def act(self, game):
        turn = game.turn_number
        decision = super().act(game)
        row = self.snapshots[turn]
        (board, _, edges), slot, _, _ = decision
        if row["nearest"] <= 6:
            moves = edges[:, 0] == KINDS.index("move")
            enter = moves & (edges[:, 3] == self.hq)
            row["can_enter"] = row.get("can_enter", False) or bool(enter.any())
            row["entered"] = row.get("entered", False) or bool(enter[slot])
            row["left"] = row.get("left", False) or bool(moves[slot] and edges[slot, 2] == self.hq)
            row["last_guard"] = int(board[20].flatten()[self.hq])
        return decision


if __name__ == "__main__":
    run(Guard, 66801)
