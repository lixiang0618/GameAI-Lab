"""Fill the missing shared-parent control for the two cutoff evaluations."""
from itertools import product
from .mixk75901 import torch, hashlib, json, OUT, REF, load, duel, ordered
from .threat_trial import PIN, SOURCE


def main():
    torch.set_num_threads(1)
    path = SOURCE / "step3323904.pt"
    assert hashlib.sha256(path.read_bytes()).hexdigest() == PIN
    parent = path.relative_to(OUT).as_posix()
    net, steps = load(parent)
    assert steps == 3323904
    ref, steps = load(REF)
    assert steps == 3241984
    root = OUT / "test79501"
    root.mkdir(exist_ok=False)

    def job(seed, board, seat):
        game = duel(net, ref, seed, seat, 16384, board)
        return f"{seed}-old-{board}-{seat}.json", dict(board=board, reference=REF, parent=parent, game=game)

    seeds = [i for first in (79201,79301) for i in range(first, first+16)]
    for name, data in ordered(job, product(seeds, ("valley","forward","open"), (1,2)), 79501):
        with (root/name).open("x") as f:
            json.dump(data, f, allow_nan=False)
        print(name, data["game"]["result"], flush=True)
    print("TEST_COMPLETE")


if __name__=="__main__":
    main()
