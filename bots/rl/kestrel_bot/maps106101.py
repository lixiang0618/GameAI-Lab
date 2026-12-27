"""Frozen map generalization, paired by engine seed and seat."""
from .history104601 import play, s, json, ordered
from .evaluate import BOARDS


def job(seed,seat,mid=False):
    s.init()
    if mid:
        s.policy,step = s.load(s.ROOT+"step3282944.pt")
        assert step==3282944
    return f"{seed}-{seat}.json",{
        key:play(s.policy,s.lane.enemy,seed,seat,BOARDS[key])
        for key in ("valley","forward")}


if __name__=="__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--mid",action="store_true")
    mid = parser.parse_args().mid
    first = 106201 if mid else 106101
    root = s.train.OUT/f"test{first}"
    root.mkdir(exist_ok=False)
    jobs = [(seed,seat,mid) for seed in range(106101,106165) for seat in (1,2)]
    for name,rows in ordered(job,jobs,first):
        with (root/name).open("x") as f:
            json.dump(rows,f,allow_nan=False)
        print(name,flush=True)
    print("TEST_COMPLETE")
