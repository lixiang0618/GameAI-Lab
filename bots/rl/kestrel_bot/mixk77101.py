"""Paired native policy substitution against identical seat-one control."""
from itertools import product
from .mixk75901 import torch, json, OUT, REF, load, duel, ordered


def run():
    torch.set_num_threads(1)
    ref,steps = load(REF)
    assert steps==3241984
    root = OUT/"test77101"
    root.mkdir(exist_ok=False)

    def job(seed,board):
        game = duel(ref,ref,seed,1,16384,board)
        return f"{seed}-{board}.json",dict(game,board=board,path=REF,reference=REF)

    jobs = list(product(range(77001,77033),("valley","forward","open")))
    for name,g in ordered(job,jobs,77101):
        with (root/name).open("x") as f:
            json.dump(g,f,allow_nan=False)
        print(name,g["result"],g["round"])
    print("TEST_COMPLETE")


if __name__=="__main__":
    run()
