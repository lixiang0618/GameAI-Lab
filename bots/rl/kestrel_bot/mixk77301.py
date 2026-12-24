"""Compare seat imbalance in both frozen policies on matched forward maps."""
from itertools import product
from .mixk75901 import torch, hashlib, json, OUT, PATH, PIN, REF, load, duel, ordered
from .evaluate import BOARDS


def run():
    torch.set_num_threads(1)
    assert hashlib.sha256((OUT/PATH).read_bytes()).hexdigest()==PIN
    mix,steps = load(PATH)
    assert steps==3569664
    ref,steps = load(REF)
    assert steps==3241984
    root = OUT/"test77301"
    root.mkdir(exist_ok=False)
    assert "forward_open" not in BOARDS
    BOARDS["forward_open"] = [["p" if x=="w" else x for x in row] for row in BOARDS["forward"]]

    def job(seed,board,label):
        net,path = (mix,PATH) if label=="mix" else (ref,REF)
        game = duel(net,net,seed,1,16384,board)
        return f"{seed}-{board}-{label}.json",dict(game,board=board,path=path,reference=path)

    jobs = list(product(range(77201,77225),("forward","forward_open"),("mix","ref")))
    for name,g in ordered(job,jobs,77301):
        with (root/name).open("x") as f:
            json.dump(g,f,allow_nan=False)
        print(name,g["result"],g["round"])
    print("TEST_COMPLETE")


if __name__=="__main__":
    run()
