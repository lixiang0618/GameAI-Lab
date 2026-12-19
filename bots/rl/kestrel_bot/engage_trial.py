"""Separate failure to engage from failure to clear, with fresh per-state RNGs."""
import json
import sys
import torch
from .mass_trial import DoubleProbe, search_copy, encode, TERRAIN
from .temp_trial import Independent, Cooler
from .evaluate import match
from .duel import load
from .eval_pool import ordered
from .train import OUT


def sample(game, home, actor, base):
    rows = []
    for seed in range(base, base + 128):
        g = search_copy(game)
        bot = type(actor)(actor.policy, True, seed)
        initial = g.get_unit_at_position(*home).health
        for step in range(513):
            target = g.get_unit_at_position(*home)
            cleared = target is None or target.player == game.current_player
            if cleared or g.game_over or g.current_player != game.current_player:
                rows.append(dict(cleared=cleared, steps=step, hp=0 if cleared else int(target.health)))
                break
            bot.act(g)
        else:
            raise ValueError("turn too long")
    return dict(base=base, initial=int(initial), rows=rows)


class Observer(DoubleProbe):
    def __init__(self, actor, index):
        super().__init__(actor)
        self.index = index

    def act(self, game):
        turn = game.turn_number
        if turn not in self.rows:
            board = encode(game)[0][0]
            h = ((board[TERRAIN.index("h")] > 0) & (board[9] > 0)).flatten().nonzero().item()
            if board[20].flatten()[h] < 0:
                i = h if game.current_player == 1 else 224-h
                base = 800000 + self.index * 100000 + len(self.rows) * 128
                actor = self.actor
                if self.swap:
                    cls = Independent if isinstance(actor, Cooler) else Cooler
                    actor = cls(actor.policy, True, base)
                self.rows[turn] = sample(game, (i % 15, i // 15), actor, base)
        return self.actor.act(game)
def run():
    swap = "--swap" in sys.argv
    torch.set_num_threads(1)
    root = OUT / ("swap63301" if swap else "engage63301")
    root.mkdir(exist_ok=False)
    policy, _ = load("streams6492/batch2048/step3364864.pt")
    def include(path):
        g = json.loads(path.read_text())
        return bool(g["hq_turns"]) and g["result"] == "win" or g["reason"] == "hq_capture"

    jobs = [(p,) for folder in ("hq63201", "fresh63301")
            for p in sorted((OUT / folder).glob("*.json")) if include(p)]
    if len(jobs) != 14:
        raise ValueError(jobs)

    def replay(path):
        old = json.loads(path.read_text())
        cls = Independent if old["temp"] == 1 else Cooler
        observer = Observer(cls(policy, True, old["base"]), jobs.index((path,)))
        observer.swap = swap
        g = match(observer, "K", old["seed"], old["seat"], 16384, old["board"])
        if any(old[k] != json.loads(json.dumps(v)) for k, v in g.items() if k != "seconds"):
            raise ValueError(path)
        if set(map(str, observer.rows)) != set(old["hq_turns"]):
            raise ValueError(path)
        return path.name, observer.rows

    for name, rows in ordered(replay, jobs, 63301):
        (root / name).write_text(json.dumps(rows))
        print(name, len(rows), flush=True)
    print("SWAP_COMPLETE" if swap else "ENGAGE_COMPLETE")



if __name__ == "__main__":
    run()
