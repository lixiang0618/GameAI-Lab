"""Read-only HQ response tracing on independent development seeds."""
import argparse
import json
import torch
from . import KINDS, TERRAIN
from .duel import load
from .evaluate import match
from .train import OUT


class HQTrace:
    def __init__(self, policy):
        self.policy = policy
        self.turns = {}
        self.hq = None

    def act(self, game):
        turn = game.turn_number
        decision = self.policy.act(game)
        # The stored input is the pre-action board in the actor's orientation.
        (board, _, edges), slot, _, _ = decision
        if self.hq is None:
            homes = (board[TERRAIN.index("h")] > 0) & (board[9] > 0)
            self.hq = homes.flatten().nonzero().item()
        h = self.hq
        if board[20].flatten()[h].item() < 0:
            entry = self.turns.setdefault(turn, dict(actions=0, offered=0, attacks=0,
                                                    initial_hp=board[10].flatten()[h].item()))
            targets = (edges[:, 0] == KINDS.index("attack")) & (edges[:, 3] == h)
            entry["actions"] += 1
            entry["offered"] += int(targets.any())
            entry["attacks"] += int(targets[slot])
        return decision


def main():
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint")
    p.add_argument("--first", type=int, default=57101)
    args = p.parse_args()
    torch.set_num_threads(1)
    policy, steps = load(args.checkpoint)
    root = (OUT / args.checkpoint).parent / f"hq-{steps}-{args.first}"
    root.mkdir(exist_ok=True)
    from .eval_pool import ordered
    def play_one(board, bot, seed, seat):
        observer = HQTrace(policy)
        report = match(observer, bot, seed, seat, 4096, board)
        report.update(board=board, checkpoint=args.checkpoint, hq_turns=observer.turns)
        return report

    jobs = []
    paths = []
    for board in ("valley", "mirror"):
        for bot in ("K", "B"):
            for seed in range(args.first, args.first+4):
                for seat in (1, 2):
                    path = root / f"{board}-{bot}-{seed}-{seat}.json"
                    if path.exists():
                        continue
                    jobs.append((board, bot, seed, seat))
                    paths.append(path)
    for path, report in zip(paths, ordered(play_one, jobs, args.first), strict=True):
        temp = path.with_suffix(".tmp")
        temp.write_text(json.dumps(report))
        temp.replace(path)
        print(path.name, report["result"], report["reason"], len(report["hq_turns"]), flush=True)


if __name__ == "__main__":
    main()
