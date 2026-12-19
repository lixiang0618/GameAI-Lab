"""Independent mirror trial against held-out scripted opponents, including early endings."""
from collections import Counter
from itertools import product
import json
import torch
from .train import OUT
from .duel import load
from .evaluate import match
from .eval_pool import ordered
from .reflect_eval import Reflected, reflect, undo_clockwise
from .mirror_extend import Attrition


def run(arm, first=61401, board="mirror"):
    ck = f"{arm}/batch2048/step3364864.pt"
    net, _ = load(ck)
    aligned = Reflected(net, reflect if board=="mirror" else undo_clockwise)
    root = OUT/f"orientation{first}"/arm
    root.mkdir(parents=True, exist_ok=False)

    def play(bot,seed,seat):
        def one(policy,late=None):
            observer = Attrition(policy,seat,late)
            r = match(observer,bot,seed,seat,8192,board)
            r.update(prefix_sha=observer.prefix.hexdigest(),attrition=dict(observer.stats))
            return r
        native = one(net)
        late = one(net,aligned) if native["decisions"]>4096 else None
        if late is not None and (late["prefix_sha"] != native["prefix_sha"] or
                late["potential_samples"][:33] != native["potential_samples"][:33]):
            raise ValueError("Prefix mismatch")
        return dict(checkpoint=ck,board=board,native=native,late=late,early=one(aligned))

    jobs = list(product(("AdvancedBot","MasterBot"),range(first,first+4),(1,2)))
    counts = Counter()
    for (bot,seed,seat),r in zip(jobs,ordered(play,jobs,first),strict=True):
        with (root/f"{bot}-{seed}-{seat}.json").open("x") as out:
            json.dump(r,out)
        for mode in ("native","late","early"):
            counts[mode,(r[mode] or r["native"])["result"]] += 1
        print(arm,bot,seed,seat,counts,flush=True)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--first", type=int, required=True)
    parser.add_argument("--board", choices=("mirror","rotate"), required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    for arm in ("streams6492","mixed6492"):
        run(arm,args.first,args.board)
    print("ORIENTATION_COMPLETE",flush=True)
