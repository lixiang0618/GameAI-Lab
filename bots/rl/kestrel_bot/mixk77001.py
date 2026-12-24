"""Independent native duels for frozen round-20 probes."""
from itertools import product
from .mixk76801 import Values, torch, hashlib, json, OUT, PATH, PIN, REF, load, duel, ordered


def run():
    torch.set_num_threads(1)
    assert hashlib.sha256((OUT/PATH).read_bytes()).hexdigest()==PIN
    net,_ = load(PATH)
    ref,steps = load(REF)
    assert steps==3241984
    root = OUT/"test77001"
    root.mkdir(exist_ok=False)

    def job(seed,board,seat):
        actor = Values(net)
        game = duel(actor,ref,seed,seat,16384,board)
        frame = next((f for f in actor.frames if f["rounds"]==20),None)
        return f"{seed}-{board}-{seat}.json",dict(game,frame=frame,board=board,path=PATH,reference=REF)

    jobs = list(product(range(77001,77033),("valley","forward","open"),(1,2)))
    for name,g in ordered(job,jobs,77001):
        with (root/name).open("x") as f:
            json.dump(g,f,allow_nan=False)
        print(name,g["result"],g["round"],g["frame"] is not None)
    print("TEST_COMPLETE")


if __name__=="__main__":
    run()
