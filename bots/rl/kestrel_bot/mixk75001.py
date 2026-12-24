"""Replay archived HQ reversal without changing policy RNG or actions."""
import json
import torch
from . import KINDS
from .duel import load
from .evaluate import match
from .hq_trace import HQTrace
from .mixk73601 import PATH
from .mixk74401 import truncate
from .mixk74701 import Ahead
from .train import OUT


class Audit(HQTrace):
    @torch.no_grad()
    def act(self, game):
        turn = game.turn_number
        decision = super().act(game)
        if turn in self.turns:
            state, slot, _, _ = decision
            targets = (state[2][:,0]==KINDS.index("attack")) & (state[2][:,3]==self.hq)
            if targets.any():
                probs = self.policy.net([state])[0].probs
                kept = truncate(probs)
                row = self.turns[turn]
                row.setdefault("mass", []).append([self.policy.steps, float(probs[0,targets].sum()),
                    float(kept[0,targets].sum()/kept.sum()), bool(targets[slot])])
        return decision


def run():
    torch.set_num_threads(1)
    net, _ = load(PATH)
    root = OUT/"test75001"
    root.mkdir(exist_ok=False)
    for source, step in [(74801,1024),(73801,16384)]:
        old = json.loads((OUT/f"test{source}/73811-K-1.json").read_text())
        actor = Audit(Ahead(net, switch=step))
        row = match(actor, "K", 73811, 1, 16384, "valley")
        assert all(json.loads(json.dumps(row[k])) == old[k] for k in
                   ("decisions","reason","position","result","potential_samples","taken"))
        with (root/f"{source}.json").open("x") as f:
            json.dump(dict(row, turns=actor.turns), f, allow_nan=False)
        print(source,row["result"],row["decisions"],flush=True)
        for t, r in actor.turns.items():
            mass = r.get("mass", [])
            print(t,r["actions"],r["offered"],r["attacks"],sum(x[2]==0 for x in mass))
    print("TEST_COMPLETE")


if __name__ == "__main__":
    run()
