"""Four frozen policies on the same development openings."""
from itertools import product
from .mixk75901 import torch, hashlib, json, OUT, REF, load, duel, ordered
from .evaluate import match
from .cap79101_review import audit


def main(repeat=False, external=False):
    if external and repeat:
        raise ValueError("Use separate development batches")
    first = 79801 if external else 79301 if repeat else 79201
    torch.set_num_threads(1)
    models = {}
    for path, pin in audit(OUT).items():
        assert hashlib.sha256((OUT/path).read_bytes()).hexdigest() == pin
        models[path], steps = load(path)
        assert steps == 3569664
    reference = "slow/step1815552.pt" if external else REF
    ref, steps = load(reference)
    assert steps == (1815552 if external else 3241984) and len(models)==4
    root = OUT/f"test{first}"
    root.mkdir(exist_ok=False)

    def job(name, seed, board, seat):
        games = {}
        for path, net in models.items():
            games[path] = (duel(net,ref,seed,seat,16384,board) if name in ("old","champion")
                           else match(net,name,seed,seat,16384,board))
        return f"{seed}-{name}-{board}-{seat}.json",dict(games=games,board=board,opponent=name,reference=reference)

    names = ("champion","AdvancedBot","MasterBot") if external else ("old","B","K")
    jobs = product(names,range(first,first+16),("valley","forward","open"),(1,2))
    for name, g in ordered(job,jobs,first):
        with (root/name).open("x") as f:
            json.dump(g,f,allow_nan=False)
        print(name,*(x["result"] for x in g["games"].values()),flush=True)
    print("TEST_COMPLETE")


if __name__=="__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--repeat", action="store_true")
    parser.add_argument("--external", action="store_true")
    main(**vars(parser.parse_args()))
