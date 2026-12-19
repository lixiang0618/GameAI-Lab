import json
import torch
from . import encode, TERRAIN

from .temp_trial import Independent, Cooler
from .evaluate import match
from .duel import load
from .eval_pool import ordered
from .train import OUT


"""Joint probability of immediate HQ clears and sampled full-turn responses."""
import math
from .double_trial import strikes, search_copy, play


@torch.no_grad()
def score(game, home, hits, actor):
    g = search_copy(game)
    terms = []
    for hit in hits:
        sequence = []
        if hit["start"] is not None:
            sequence.append(("move", hit["start"], hit["src"]))
        sequence.append(("attack", hit["src"], home))
        for key in sequence:
            (board, info, edges), actions = encode(g)
            rows = edges.tolist()
            order = sorted(range(len(rows)), key=rows.__getitem__)
            dist, _ = actor.policy([(board, info, edges[order])])
            temp = 0.8 if isinstance(actor, Cooler) else 1.
            logs = (dist.logits / temp).log_softmax(-1).flatten()
            idx, = [j for j, i in enumerate(order)
                    if (actions[i].kind, actions[i].src, actions[i].dst) == key]
            terms.append(float(logs[idx]))
            play(g, actions[order[idx]])
    if g.get_unit_at_position(*home) is not None:
        raise ValueError(home)
    return terms


def investigate(game, home, actor):
    routes = []
    for clone, first in strikes(game, home):
        if first["after"] == 0:
            routes.append(score(game, home, [first], actor))
        elif not clone.game_over and clone.current_player == game.current_player:
            for _, second in strikes(clone, home, first["src"]):
                if second["after"] == 0:
                    routes.append(score(game, home, [first, second], actor))
    mass = math.fsum(math.exp(sum(t)) for t in routes)
    if not 0 <= mass <= 1.00001:
        raise ValueError(mass)
    cleared = 0
    for seed in range(32):
        g = search_copy(game)
        bot = type(actor)(actor.policy, True, 710000 + seed)
        for _ in range(512):
            target = g.get_unit_at_position(*home)
            if target is None or target.player == game.current_player:
                cleared += 1
                break
            if g.game_over or g.current_player != game.current_player:
                break
            bot.act(g)
        else:
            raise ValueError("turn too long")
    return dict(routes=routes, mass=mass, cleared=cleared, samples=32)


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
                self.rows[turn] = investigate(game, (i % 15, i // 15), self.actor)
        return self.actor.act(game)


def run(control=False):
    torch.set_num_threads(1)
    root = OUT / ("clear63301" if control else "mass63301")
    root.mkdir(exist_ok=False)
    policy, _ = load("streams6492/batch2048/step3364864.pt")
    def include(path):
        g = json.loads(path.read_text())
        return bool(g["hq_turns"]) and g["result"] == "win" if control else g["reason"] == "hq_capture"

    jobs = [(p,) for folder in ("hq63201", "fresh63301")
            for p in sorted((OUT / folder).glob("*.json")) if include(p)]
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
    print("MASS_COMPLETE")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--control", action="store_true")
    run(parser.parse_args().control)
