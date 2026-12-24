"""Independent replication of the frozen map-by-late-K contrast."""
from itertools import product
from .pair77601 import torch, hashlib, json, OUT, PATH, PIN, REF, PAIR, SHA, NO_K, load, duel, ordered


def run():
    torch.set_num_threads(1)
    models = {}
    for path,pin in (*NO_K,(PATH,PIN),(PAIR,SHA)):
        assert hashlib.sha256((OUT/path).read_bytes()).hexdigest()==pin
        models[path],steps = load(path)
        assert steps==3569664
    ref,steps = load(REF)
    assert steps==3241984
    root = OUT/"test78001"
    root.mkdir(exist_ok=False)

    def job(seed,board,seat):
        games = {path:duel(net,ref,seed,seat,16384,board) for path,net in models.items()}
        return f"{seed}-{board}-{seat}.json",dict(games=games,board=board,reference=REF)

    jobs = list(product(range(78001,78017),("forward","open"),(1,2)))
    for name,g in ordered(job,jobs,78001):
        with (root/name).open("x") as f:
            json.dump(g,f,allow_nan=False)
        print(name,*(x["result"] for x in g["games"].values()))
    print("TEST_COMPLETE")


if __name__=="__main__":
    run()
