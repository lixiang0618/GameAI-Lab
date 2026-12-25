"""Four frozen policies on the same development openings."""
from itertools import product
from .mixk75901 import torch, hashlib, json, OUT, REF, load, duel, ordered
from .evaluate import match
from .cap79101_review import audit


def main():
    torch.set_num_threads(1)
    models = {}
    for path, pin in audit(OUT).items():
        assert hashlib.sha256((OUT/path).read_bytes()).hexdigest() == pin
        models[path], steps = load(path)
        assert steps == 3569664
    ref, steps = load(REF)
    assert steps == 3241984 and len(models)==4
    root = OUT/"test79201"
    root.mkdir(exist_ok=False)

    def job(name, seed, board, seat):
        games = {}
        for path, net in models.items():
            games[path] = (duel(net,ref,seed,seat,16384,board) if name=="old"
                           else match(net,name,seed,seat,16384,board))
        return f"{seed}-{name}-{board}-{seat}.json",dict(games=games,board=board,opponent=name,reference=REF)

    jobs = product(("old","B","K"),range(79201,79217),("valley","forward","open"),(1,2))
    for name, g in ordered(job,jobs,79201):
        with (root/name).open("x") as f:
            json.dump(g,f,allow_nan=False)
        print(name,*(x["result"] for x in g["games"].values()),flush=True)
    print("TEST_COMPLETE")


if __name__=="__main__":
    main()
