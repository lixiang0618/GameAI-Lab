"""Measure seat bias with identical frozen policies, once per map and seed."""
from itertools import product
import json
import torch
from .duel import duel, load
from .eval_pool import ordered
from .train import OUT


def run(first=62001, prefix="seat", transform=None):
    torch.set_num_threads(1)
    root = OUT / f"{prefix}{first}"
    root.mkdir(exist_ok=False)
    for arm in ("streams6492", "mixed6492"):
        path = f"{arm}/batch2048/step3364864.pt"
        left, step = load(path)
        right, _ = load(path)
        if step != 3364864:
            raise ValueError(path)

        if transform is not None:
            from .reflect_eval import Reflected
            left, right = Reflected(left, transform), Reflected(right, transform)

        def play(board, seed):
            game = duel(left, right, seed, 1, 8192, board)
            return dict(game, layout=prefix, board=board, checkpoint=path)

        jobs = product(("valley", "forward", "open"), range(first, first + 8))
        for game in ordered(play, jobs, first):
            target = root / f"{arm}-{game['board']}-{game['seed']}.json"
            tmp = target.with_suffix(".tmp")
            tmp.write_text(json.dumps(game))
            tmp.replace(target)
            print(target.name, game["result"], flush=True)
    print("SEAT_COMPLETE", flush=True)


if __name__ == "__main__":
    run()
