"""Replay a frozen duel prefix, verifying it against the original trace."""
from collections import Counter
import argparse
import json
import torch
from . import KINDS, TYPES
from .duel import load, BOARDS, setup, position_stats, OUT


def replay(models, board, game):
    seat = game["seat"]
    seed = game["seed"]
    g, _ = setup(seed, seat, "self", BOARDS[board])
    torch.manual_seed(seed)
    counts = [Counter(), Counter()]
    for i in range(1024):
        if g.game_over:
            raise ValueError("Short game")
        side = int(g.current_player != seat)
        state, slot, _, _ = models[side].act(g)
        kind, unit = state[2][slot, :2].tolist()
        c = counts[side]
        c[KINDS[kind]] += 1
        c["steps"] += 1
        if kind == 0:
            c["buy_" + TYPES[unit]] += 1
        if kind == KINDS.index("end_turn") and KINDS.index("attack") in state[2][:, 0].tolist():
            c["pass_attack"] += 1
        if (i+1) % 512 == 0:
            moves = [counts[int(p != seat)]["steps"] for p in (1, 2)]
            if dict(moves=moves, **position_stats(g, seat)) != game["trace"][(i+1)//512]:
                raise ValueError("Replay mismatch")
    for j, p in enumerate((seat, 3-seat)):
        counts[j]["gold"] = int(g.player_gold[p])
        counts[j]["hp"] = sum(int(u.health) for u in g.units if u.player == p)
        counts[j]["units"] = sum(u.player == p for u in g.units)
    return dict(seed=seed, seat=seat, rounds=g.turn_number, sides=counts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("reports", nargs="+")
    torch.set_num_threads(1)
    for path in parser.parse_args().reports:
        src = OUT / path
        d = json.loads(src.read_bytes())
        models = [load(d[k])[0] for k in ("candidate", "reference")]
        games = [replay(models, d["board"], game) for game in d["games"]]
        with src.with_name("opening-" + src.name).open("x") as f:
            json.dump(games, f)
        print(path, [sum((Counter(g["sides"][i]) for g in games), Counter()) for i in (0, 1)], flush=True)
