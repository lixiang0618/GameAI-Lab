"""Replay frozen B games without changing action selection."""
import json
import torch
from . import KINDS
from .hq_trace import HQTrace
from .conditional71701_trial import Conditional
from .duel import load
from .evaluate import match
from .eval_pool import ordered
from .train import OUT


class Watch(HQTrace):
    def act(self, game):
        turn = game.turn_number
        decision = super().act(game)
        (board, _, edges), slot, _, _ = decision
        if board[20].flatten()[self.hq] < 0:
            entry = self.turns[turn]
            entry.setdefault("responses", [])
            choices = [KINDS[k] for k, _, _, dst in edges.tolist()
                       if dst == self.hq and KINDS[k] in ("attack","paralyze")]
            k, _, _, dst = edges[slot].tolist()
            if choices or KINDS[k] == "end_turn":
                entry["responses"].append([self.policy.steps,choices,KINDS[k],dst==self.hq,
                                           round(board[21].flatten()[self.hq].item()*20)])
        return decision


def run():
    torch.set_num_threads(1)
    root = OUT / "test72001"
    root.mkdir(exist_ok=False)
    net, _ = load("mixk70001/batch2048/step3569664.pt")

    def replay(seed):
        original = json.loads((OUT/"test71901"/f"{seed}-2-B-base.json").read_text())
        actor = Conditional(net,True,seed*100)
        actor.arm = "base"
        observer = Watch(actor)
        g = match(observer,"B",seed,2,16384,"valley")
        assert actor.digest.hexdigest() == original["digest"]
        assert all(g[k]==original[k] for k in ("result","reason","decisions","round"))
        return dict(seed=seed,result=g["result"],digest=original["digest"],turns=observer.turns)

    for g in ordered(replay,[(i,) for i in range(71901,71917)],72001):
        with (root/f"{g['seed']}.json").open("x") as f:
            json.dump(g,f,allow_nan=False)
        print(g["seed"],g["result"],len(g["turns"]),flush=True)
    print("TEST_COMPLETE")


if __name__ == "__main__":
    run()
