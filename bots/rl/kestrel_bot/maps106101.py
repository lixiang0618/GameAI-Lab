"""Frozen map generalization, paired by engine seed and seat."""
from .history104601 import play, s, json, ordered
from .evaluate import BOARDS


def job(seed,seat):
    s.init()
    return f"{seed}-{seat}.json",{
        key:play(s.policy,s.lane.enemy,seed,seat,BOARDS[key])
        for key in ("valley","forward")}


if __name__=="__main__":
    root = s.train.OUT/"test106101"
    root.mkdir(exist_ok=False)
    jobs = [(seed,seat) for seed in range(106101,106165) for seat in (1,2)]
    for name,rows in ordered(job,jobs,106101):
        with (root/name).open("x") as f:
            json.dump(rows,f,allow_nan=False)
        print(name,flush=True)
    print("TEST_COMPLETE")
