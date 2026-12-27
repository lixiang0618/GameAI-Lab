"""Offline source-choice ablation only. No policy export or training."""
from .history104601 import play as duel, s, torch, json, ordered
from . import encode, play, KINDS


def swap_source(p,q,src):
    _,idx = torch.unique(src,return_inverse=True)
    def group(x):
        return x.new_zeros(int(idx.max())+1).scatter_add_(0,idx,x)
    target = group(q)*(p.sum()/q.sum())
    result = p*(target/group(p))[idx]
    assert torch.allclose(group(result),target,atol=1e-10,rtol=1e-8)
    return result


class Probe:
    def __init__(self,destination=False):
        self.destination = destination

    def act(self,g):
        state,edges = encode(g)
        dist,_ = s.policy([state])
        e = state[2]
        mask = e[:,0]==KINDS.index("move")
        if mask.any() and (self.destination or torch.unique(e[mask,2]).numel()>1):
            ref,_ = s.lane.enemy([state])
            p = dist.probs[0].double()
            before = p[mask].sum()
            x,y = p[mask],ref.probs[0,mask].double()
            if self.destination:
                y = y*(before/y.sum())
                x,y = y,x
            p[mask] = swap_source(x,y,e[mask,2])
            assert torch.isclose(p[mask].sum(),before,atol=1e-10,rtol=1e-8)
            dist = torch.distributions.Categorical(probs=p.float()[None,:])
        play(g,edges[dist.sample().item()])


def job(seed,seat,destination=False):
    s.init()
    return f"{seed}-{seat}.json",{tag:duel(net,s.lane.enemy,seed,seat)
        for tag,net in (("base",s.policy),("dest" if destination else "source",Probe(destination)))}


if __name__=="__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--destination",action="store_true")
    parser.add_argument("--replicate",action="store_true")
    args = parser.parse_args()
    dest = args.destination or args.replicate
    first = 106001 if args.replicate else (105901 if dest else 105801)
    root = s.train.OUT/f"test{first}"
    root.mkdir(exist_ok=False)
    jobs = [(seed,seat,dest) for seed in range(first,first+64) for seat in (1,2)]
    for name,rows in ordered(job,jobs,first):
        with (root/name).open("x") as f:
            json.dump(rows,f,allow_nan=False)
        print(name,flush=True)
    print("TEST_COMPLETE")
