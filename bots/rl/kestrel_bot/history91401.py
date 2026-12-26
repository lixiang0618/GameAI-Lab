"""Frozen historical policy comparison on identical valley K decisions."""
from .coverage82901 import s, torch, rng, pickle, json, KINDS, TERRAIN
from .eval_pool import ordered


@torch.no_grad()
def job(index, offset, reverse=False):
    s.init()
    old, current = s.lane.enemy, s.policy
    if reverse:
        s.policy = old
    s.lane.pool = [None]
    s.lane.cursor = 0
    raw = s.sample(index,80,pickle.dumps(s.policy.state_dict()),fixed_seat=1+index%2,
                   horizon=1024,seed_offset=offset,gae_span=512)
    before = rng()
    arrays,_ = pickle.loads(raw)
    boards,info,edges,sizes,acts,logs,*_ = map(torch.from_numpy,arrays)
    rows = []
    for i,e in enumerate(edges.split(sizes.tolist())):
        b = boards[i]
        sites = ((b[TERRAIN.index("b")]>0)&(b[9]>0)&(b[20]<0)).flatten()
        attacks = e[:,0]==KINDS.index("attack")
        guard = attacks & sites[e[:,3].clamp(max=224)]
        if not guard.any():
            continue
        row = dict(step=i,selected=int(guard[acts[i]]))
        for tag,net in (("old",old),("current",current)):
            dist,_ = net([(b,info[i],e)])
            if net is s.policy:
                assert torch.isclose(dist.logits[0,acts[i]],logs[i],atol=1e-5)
            p = dist.probs[0]
            row[tag] = [float(p[guard].sum()),float(p[attacks].sum()),int(guard[p.argmax()])]
        rows.append(row)
    assert before==rng()
    return f"{offset}-{index}.json",rows


def main(reverse=False):
    first = 93001 if reverse else 91401
    root = s.train.OUT/f"test{first}"
    root.mkdir(exist_ok=False)
    jobs = [(i,88201+100*j,reverse) for j in range(32) for i in range(4)]
    for name,rows in ordered(job,jobs,first):
        with (root/name).open("x") as f:
            json.dump(rows,f,allow_nan=False)
        print(name,flush=True)
    print("TEST_COMPLETE")


if __name__=="__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--reverse", action="store_true")
    main(parser.parse_args().reverse)
