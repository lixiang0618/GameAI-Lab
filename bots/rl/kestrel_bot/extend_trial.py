"""Replay unfinished native games and verify both action prefixes before extension."""
import json
import torch
from .canonical_trial import Canonical
from .duel import load
from .eval_pool import ordered
from .evaluate import BOARDS
from .train import OUT, setup, check, position_stats, outcome


def extend(path):
    report = json.loads(path.read_text())
    old = report["games"][0]
    policy, _ = load(report["checkpoint"])
    players = [Canonical(policy), Canonical(policy)]
    g, _ = setup(old["seed"], 1, "self", BOARDS[old["board"]])
    torch.manual_seed(old["seed"])
    moves = [0, 0]
    tail = []
    verified = False
    while not g.game_over:
        i = g.current_player - 1
        if not verified and moves[i] == 8192:
            if (moves != old["moves"] or position_stats(g, 1) != old["position"]
                    or [p.digest.hexdigest() for p in players] != old["hashes"]):
                raise ValueError(path)
            verified = True
        if moves[i] >= 16384:
            break
        if sum(moves) % 128 == 0:
            check()
            if verified:
                tail.append(position_stats(g, 1))
        players[i].act(g)
        moves[i] += 1
    if not verified:
        raise ValueError(path)
    return dict(source=path.name, verified=True, moves=moves, tail=tail,
                result=outcome(g, 1), reason=g.end_reason, position=position_stats(g, 1))


if __name__ == "__main__":
    torch.set_num_threads(1)
    paths = [p for p in sorted((OUT / "quarter62201").glob("*.json"))
             if json.loads(p.read_text())["games"][0]["result"] == "open"]
    if len(paths) != 2:
        raise ValueError(paths)
    root = OUT / "extend62201"
    root.mkdir(exist_ok=False)
    for report in ordered(extend, [(p,) for p in paths], 62201):
        (root / report["source"]).write_text(json.dumps(report))
        print(report["source"], report["result"], report["position"], flush=True)
    print("EXTEND_COMPLETE")
