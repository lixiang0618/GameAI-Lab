"""Independent development openings: measure persistent adjacency before HQ entry."""
import hashlib
import json
from itertools import product
import torch
from .duel import load
from .eval_pool import ordered
from .evaluate import match
from .mixk73601 import PATH, PIN
from .mixk74701 import Ahead
from .train import OUT, position_stats


class Observe(Ahead):
    def __init__(self, net):
        super().__init__(net, switch=1024)
        self.history = []
        self.hq = None

    def act(self, game):
        seat = game.current_player
        if self.hq is None:
            self.hq, = [(x,y) for y in range(15) for x in range(15)
                        if (t:=game.grid.get_tile(x,y)).type=="h" and t.player==seat]
        if not self.history or self.history[-1]["rounds"] != game.turn_number:
            x,y = self.hq
            def near(player):
                return min((abs(u.x-x)+abs(u.y-y) for u in game.units
                            if u.player==player), default=99)
            self.history.append(dict(step=self.steps, own=near(seat), enemy=near(3-seat),
                                     **position_stats(game,seat)))
        return super().act(game)


def run():
    torch.set_num_threads(1)
    assert hashlib.sha256((OUT/PATH).read_bytes()).hexdigest() == PIN
    net, _ = load(PATH)
    root = OUT/"test75401"
    root.mkdir(exist_ok=False)

    def job(seed, seat):
        actor = Observe(net)
        row = match(actor,"K",seed,seat,8192,"valley")
        return dict(row, history=actor.history, active=actor.active, snapshot=actor.snapshot)

    for row in ordered(job, product(range(75401,75449),(1,2)),75401):
        name = "{seed}-{seat}.json".format(**row)
        with (root/name).open("x") as f:
            json.dump(row,f,allow_nan=False)
        print(name,row["active"],row["result"],flush=True)
    print("TEST_COMPLETE")


if __name__ == "__main__":
    run()
