"""Frozen paired evaluation only. Both seats use the same engine seed."""
from .coverage82901 import s, torch, json, random, np
from .eval_pool import ordered


@torch.no_grad()
def play(net,seed,seat,opponent):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    g,enemy = s.train.setup(seed,seat,opponent)
    s.train.respond(g,seat,enemy)
    age = 0
    marks = {}
    while not g.game_over and age<8192:
        if age in (1024,4096) or (g.turn_number>=200 and "round200" not in marks):
            point = dict(age=age,**s.train.position_stats(g,seat))
            if age in (1024,4096):
                marks[str(age)] = point
            if g.turn_number>=200:
                marks.setdefault("round200",point)
        net.act(g)
        s.train.respond(g,seat,enemy)
        age += 1
    return dict(seed=seed,seat=seat,opponent=opponent,age=age,result=s.train.outcome(g,seat),
                marks=marks,position=s.train.position_stats(g,seat),
                reason=g.end_reason if g.game_over else "open")


def job(seed,seat,opponent):
    s.init()
    return f"{seed}-{seat}.json",[play(net,seed,seat,opponent) for net in (s.lane.enemy,s.policy)]


if __name__=="__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--first",type=int,default=104201)
    parser.add_argument("--opponent",choices=["B","MasterBot","AdvancedBot","K"],default="B")
    args = parser.parse_args()
    root = s.train.OUT/f"test{args.first}"
    root.mkdir(exist_ok=False)
    jobs = [(seed,seat,args.opponent) for seed in range(args.first,args.first+64) for seat in (1,2)]
    for name,rows in ordered(job,jobs,args.first):
        with (root/name).open("x") as f:
            json.dump(rows,f,allow_nan=False)
        print(name,flush=True)
    print("TEST_COMPLETE")
