"""Test two consecutive attack sequences on copies of seven HQ losses."""
import json
import torch
from . import encode, TERRAIN
from .probe_trial import hit, search_copy, play, actions
from .temp_trial import Independent, Cooler
from .evaluate import match
from .duel import load
from .eval_pool import ordered
from .train import OUT


def strikes(game, home, exclude=None):
    for edge in actions(game):
        if edge.src == exclude:
            continue
        if edge.kind == "attack" and edge.dst == home:
            copy = search_copy(game)
            yield copy, hit(copy, edge, None)
        elif edge.kind == "move":
            copy = search_copy(game)
            play(copy, edge)
            attack = next((a for a in actions(copy) if a.kind == "attack"
                           and a.src == edge.dst and a.dst == home), None)
            if attack:
                yield copy, hit(copy, attack, edge.src)


def investigate(game, home):
    best = None
    count = 0
    for clone, first in strikes(game, home):
        if first["after"] == 0 or clone.game_over or clone.current_player != game.current_player:
            continue
        for _, second in strikes(clone, home, first["src"]):
            count += 1
            if best is None or second["after"] < best[1]["after"]:
                best = [first, second]
    return dict(count=count, best=best)


class DoubleProbe:
    def __init__(self, actor):
        self.actor = actor
        self.rows = {}

    def act(self, game):
        turn = game.turn_number
        if turn not in self.rows:
            board = encode(game)[0][0]
            h = ((board[TERRAIN.index("h")] > 0) & (board[9] > 0)).flatten().nonzero().item()
            if board[20].flatten()[h] < 0:
                i = h if game.current_player == 1 else 224-h
                self.rows[turn] = investigate(game, (i % 15, i // 15))
        return self.actor.act(game)


def run():
    torch.set_num_threads(1)
    root = OUT / "double63301"
    root.mkdir(exist_ok=False)
    policy, _ = load("streams6492/batch2048/step3364864.pt")
    jobs = [(p,) for folder in ("hq63201", "fresh63301")
            for p in sorted((OUT / folder).glob("*.json")) if json.loads(p.read_text())["reason"] == "hq_capture"]
    if len(jobs) != 7:
        raise ValueError(jobs)

    def replay(path):
        old = json.loads(path.read_text())
        cls = Independent if old["temp"] == 1 else Cooler
        observer = DoubleProbe(cls(policy, True, old["base"]))
        g = match(observer, "K", old["seed"], old["seat"], 16384, old["board"])
        if any(old[k] != json.loads(json.dumps(v)) for k, v in g.items() if k != "seconds"):
            raise ValueError(path)
        if set(map(str, observer.rows)) != set(old["hq_turns"]):
            raise ValueError(path)
        return path.name, observer.rows

    for name, rows in ordered(replay, jobs, 63301):
        (root / name).write_text(json.dumps(rows))
        print(name, len(rows), flush=True)
    print("DOUBLE_COMPLETE")


if __name__ == "__main__":
    run()
