"""Frozen 2x2 generalization test: original/forward factories x water/plain."""
from itertools import product
from .mixk75901 import torch, hashlib, json, OUT, PATH, PIN, REF, load, duel, ordered
from .evaluate import BOARDS


def run():
    torch.set_num_threads(1)
    assert hashlib.sha256((OUT/PATH).read_bytes()).hexdigest()==PIN
    net,_ = load(PATH)
    ref,steps = load(REF)
    assert steps==3241984
    root = OUT/"test77201"
    root.mkdir(exist_ok=False)
    assert "forward_open" not in BOARDS
    BOARDS["forward_open"] = [["p" if x=="w" else x for x in row] for row in BOARDS["forward"]]
    for board in ("valley","forward"):
        dry = "open" if board=="valley" else "forward_open"
        assert [(i,j) for i,row in enumerate(BOARDS[board]) for j,x in enumerate(row) if x=="w"]==[
            (i,j) for i,row in enumerate(BOARDS[board]) for j,x in enumerate(row) if x!=BOARDS[dry][i][j]]

    def job(seed,board,seat):
        game = duel(net,ref,seed,seat,16384,board)
        return f"{seed}-{board}-{seat}.json",dict(game,board=board,path=PATH,reference=REF)

    jobs = list(product(range(77201,77225),("valley","open","forward","forward_open"),(1,2)))
    for name,g in ordered(job,jobs,77201):
        with (root/name).open("x") as f:
            json.dump(g,f,allow_nan=False)
        print(name,g["result"],g["round"])
    print("TEST_COMPLETE")


if __name__=="__main__":
    run()
