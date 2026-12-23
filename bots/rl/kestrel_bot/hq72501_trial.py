"""Compare early exposure to the same K openings across archived policies."""
from itertools import product
import json
import torch
from .hq72301_trial import Track
from .duel import load
from .evaluate import match
from .independent_trial import Independent
from .train import OUT, position_stats
from .eval_pool import ordered


class Opening(Track):
    def act(self, game):
        turn = game.turn_number
        before = position_stats(game,game.current_player) if turn not in self.turns else None
        decision = super().act(game)
        if before and turn in self.turns:
            self.turns[turn]["before"] = before
        return decision


def run():
    torch.set_num_threads(1)
    paths = dict(anchor="extend64201/batch2048/step3364864.pt",mixk="mixk70001/batch2048/step3569664.pt")
    nets = {k:load(v)[0] for k,v in paths.items()}
    root = OUT/"test72501"
    root.mkdir(exist_ok=False)

    def play(seed,board,seat,model):
        actor = Opening(Independent(nets[model],True,seed*100))
        g = match(actor,"K",seed,seat,8192,board,round_limit=40)
        return dict(g,board=board,model=model,path=paths[model],turns=actor.turns)

    jobs = product(range(72501,72533),("valley","open","forward"),(1,2),paths)
    for g in ordered(play,jobs,72501):
        p=root/"{seed}-{board}-{seat}-{model}.json".format(**g)
        with p.open("x") as out:
            json.dump(g,out,allow_nan=False)
        print(p.name,g["result"],len(g["turns"]),flush=True)
    print("TEST_COMPLETE")


if __name__=="__main__":
    run()
