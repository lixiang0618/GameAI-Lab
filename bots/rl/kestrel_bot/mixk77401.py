"""Prospective replication of the policy pairing interaction on forward_open."""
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
    root = OUT/"test77401"
    root.mkdir(exist_ok=False)
    board = "forward_open"
    assert board not in BOARDS
    BOARDS[board] = [["p" if x=="w" else x for x in row] for row in BOARDS["forward"]]
    nets = {"m":(mix,PATH),"r":(ref,REF)}

    def job(seed,cell):
        a,path = nets[cell[0]]
        b,opp = nets[cell[1]]
        game = duel(a,b,seed,1,16384,board)
        return f"{seed}-{cell}.json",dict(game,board=board,path=path,reference=opp)

    jobs = list(product(range(77401,77449),("rr","mr","rm","mm")))
    for name,g in ordered(job,jobs,77401):
        with (root/name).open("x") as f:
            json.dump(g,f,allow_nan=False)
        print(name,g["result"],g["round"])
    print("TEST_COMPLETE")


if __name__=="__main__":
    run()
