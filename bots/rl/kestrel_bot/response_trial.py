"""Read-only attack probability audit for the seven occupied-HQ games."""
import json
import torch
from . import encode, KINDS, TERRAIN
from .temp_trial import Independent, Cooler
from .evaluate import match
from .duel import load
from .eval_pool import ordered
from .train import OUT


class Observer:
    def __init__(self, actor, temp):
        self.actor = actor
        self.temp = temp
        self.rows = []

    @torch.no_grad()
    def act(self, game):
        board, info, edges = encode(game)[0]
        h = ((board[TERRAIN.index("h")] > 0) & (board[9] > 0)).flatten().nonzero().item()
        if board[20].flatten()[h] < 0:
            rows = edges.tolist()
            e = edges[sorted(range(len(rows)), key=rows.__getitem__)]
            dist, _ = self.actor.policy([(board, info, e)])
            probs = (dist.logits / self.temp).softmax(-1).flatten()
            attack = (e[:, 0] == KINDS.index("attack")) & (e[:, 3] == h)
            move = e[:, 0] == KINDS.index("move")
            def distance(i):
                return (i // 15 - h // 15).abs() + (i % 15 - h % 15).abs()
            closer = move & (distance(e[:, 3]) < distance(e[:, 2]))
            self.rows.append(dict(turn=game.turn_number, targets=int(attack.sum()),
                                  attack=float(probs[attack].sum()), closer=float(probs[closer].sum()),
                                  options=int(closer.sum())))
        return self.actor.act(game)


def run():
    torch.set_num_threads(1)
    root = OUT / "response63201"
    root.mkdir(exist_ok=False)
    policy, _ = load("streams6492/batch2048/step3364864.pt")
    jobs = [(p,) for p in sorted((OUT / "hq63201").glob("*.json"))
            if json.loads(p.read_text())["hq_turns"]]
    if len(jobs) != 7:
        raise ValueError(jobs)

    def replay(path):
        old = json.loads(path.read_text())
        cls = Independent if old["temp"] == 1 else Cooler
        observer = Observer(cls(policy, True, old["base"]), old["temp"])
        g = match(observer, "K", old["seed"], old["seat"], 16384, old["board"])
        if any(old[k] != json.loads(json.dumps(v)) for k, v in g.items() if k != "seconds"):
            raise ValueError(path)
        if len(observer.rows) != sum(t["actions"] for t in old["hq_turns"].values()):
            raise ValueError(path)
        return path.name, observer.rows

    for name, rows in ordered(replay, jobs, 63201):
        (root / name).write_text(json.dumps(rows))
        print(name, len(rows), flush=True)
    print("RESPONSE_COMPLETE")


if __name__ == "__main__":
    run()
