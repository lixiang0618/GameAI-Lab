"""Paired first-game exposure, censor both histories at the same decision."""
from .coverage82901 import s, torch, pickle, json, KINDS, TERRAIN
from .eval_pool import ordered


@torch.no_grad()
def trace(index, offset, reverse):
    s.init()
    if reverse:
        s.policy = s.lane.enemy
    s.lane.pool = [None]
    s.lane.cursor = 0
    raw = s.sample(index,80,pickle.dumps(s.policy.state_dict()),fixed_seat=1+index%2,
                   horizon=1024,seed_offset=offset,gae_span=512)
    arrays, stats = pickle.loads(raw)
    end = next(iter(stats["completed"]), None)
    n = end["segment"]["steps"] if end else 1024
    boards,_,edges,sizes,acts,*_ = map(torch.from_numpy,arrays)
    occupied, eligible, selected = [], [], []
    for i,e in enumerate(edges.split(sizes.tolist())):
        if i>=n:
            break
        b = boards[i]
        sites = ((b[TERRAIN.index("b")]>0)&(b[9]>0)&(b[20]<0)).flatten()
        if sites.any():
            occupied.append(i)
            guard = (e[:,0]==KINDS.index("attack")) & sites[e[:,3].clamp(max=224)]
            if guard.any():
                eligible.append(i)
                if guard[acts[i]]:
                    selected.append(i)
    return dict(n=n,end=end,occupied=occupied,eligible=eligible,selected=selected)


def job(index, offset):
    return f"{offset}-{index}.json", [trace(index,offset,r) for r in (True,False)]


def main():
    root = s.train.OUT/"test94601"
    root.mkdir(exist_ok=False)
    jobs = [(i,94601+100*j) for j in range(32) for i in range(4)]
    for name,rows in ordered(job,jobs,94601):
        with (root/name).open("x") as f:
            json.dump(rows,f,allow_nan=False)
        print(name,flush=True)
    print("TEST_COMPLETE")


if __name__=="__main__":
    main()
