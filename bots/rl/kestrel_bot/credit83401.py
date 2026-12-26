"""Frozen PPO first-step actor derivative under a shared attack-logit shift."""
from collections import Counter, defaultdict
from .coverage82901 import s, rng, pickle, json, torch, KINDS, TERRAIN
from .eval_pool import ordered


@torch.no_grad()
def job(index,offset):
    s.init()
    s.lane.activate(index)
    weights = pickle.dumps(s.policy.state_dict())
    raw = s.sample(index,80,weights,horizon=1024,seed_offset=offset,
                   vary="pair",late_k=True,gae_span=512)
    return f"{offset}-{index}.json",summarize(raw)


@torch.no_grad()
def summarize(raw):
    before = rng()
    arrays,stats = pickle.loads(raw)
    boards,info,edges,sizes,acts,logs,adv,_ = map(torch.from_numpy,arrays)
    groups = defaultdict(Counter)
    for i,e in enumerate(edges.split(sizes.tolist())):
        attacks = e[:,0]==KINDS.index("attack")
        if not attacks.any():
            continue
        b = boards[i]
        factories = (b[TERRAIN.index("b")]>0)&(b[9]>0)&(b[20]<0)
        guard = attacks & factories.flatten()[e[:,3].clamp(max=224)]
        dist,_ = s.policy([(b,info[i],e)])
        assert torch.isclose(dist.logits[0,acts[i]],logs[i],atol=1e-5)
        for label,mask in (("guard",guard),("other",attacks & ~guard)):
            if not mask.any():
                continue
            p = float(dist.probs[0,mask].sum())
            chosen = int(mask[acts[i]])
            c = groups[label]
            c.update(n=1,selected=chosen,mass=p,score=chosen-p,
                     weighted=(chosen-p)*float(adv[i]))
    assert before==rng()
    return dict(groups=groups,adv=float(adv.double().sum()),
        square=float(adv.double().square().sum()),maps=stats["board_steps"])


def main():
    s.torch.set_num_threads(1)
    root = s.train.OUT/"test83401"
    root.mkdir(exist_ok=False)
    jobs = [(i,83401+100*j) for j in range(16) for i in range(4)]
    for name,row in ordered(job,jobs,83401):
        with (root/name).open("x") as f:
            json.dump(row,f,allow_nan=False)
        print(name,flush=True)
    print("TEST_COMPLETE")


if __name__=="__main__":
    main()
