"""Probe legal move-attack sequences on disposable copies at HQ intrusion."""
import json
import torch
from . import encode, TERRAIN
from .temp_trial import Independent, Cooler
from .evaluate import match
from .duel import load
from .eval_pool import ordered
from .train import OUT
from bots.search.monte_carlo_bot import search_copy, actions, play


class Probe:
    def __init__(self, actor):
        self.actor = actor
        self.rows = {}

    def act(self, game):
        turn = game.turn_number
        if turn not in self.rows:
            (board, _, _), edges = encode(game)
            h = ((board[TERRAIN.index("h")] > 0) & (board[9] > 0)).flatten().nonzero().item()
            if board[20].flatten()[h] < 0:
                i = h if game.current_player == 1 else 224-h
                home = (i % 15, i // 15)
                direct = [e.src for e in edges if e.kind == "attack" and e.dst == home]
                moves = []
                for e in edges:
                    if e.kind != "move":
                        continue
                    clone = search_copy(game)
                    play(clone, e)
                    if any(a.kind == "attack" and a.src == e.dst and a.dst == home
                           for a in actions(clone)):
                        moves.append((e.src, e.dst))
                self.rows[turn] = dict(home=home, direct=direct, moves=moves)
        return self.actor.act(game)


def run():
    torch.set_num_threads(1)
    root = OUT / "probe63301"
    root.mkdir(exist_ok=False)
    policy, _ = load("streams6492/batch2048/step3364864.pt")
    jobs = [(p,) for folder in ("hq63201", "fresh63301")
            for p in sorted((OUT / folder).glob("*.json")) if json.loads(p.read_text())["hq_turns"]]
    if len(jobs) != 15:
        raise ValueError(jobs)

    def replay(path):
        old = json.loads(path.read_text())
        cls = Independent if old["temp"] == 1 else Cooler
        observer = Probe(cls(policy, True, old["base"]))
        g = match(observer, "K", old["seed"], old["seat"], 16384, old["board"])
        if any(old[k] != json.loads(json.dumps(v)) for k, v in g.items() if k != "seconds"):
            raise ValueError(path)
        if set(map(str, observer.rows)) != set(old["hq_turns"]):
            raise ValueError(path)
        return path.name, observer.rows

    for name, rows in ordered(replay, jobs, 63301):
        (root / name).write_text(json.dumps(rows))
        print(name, len(rows), flush=True)
    print("PROBE_COMPLETE")


if __name__ == "__main__":
    run()
