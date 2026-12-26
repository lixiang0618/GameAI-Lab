"""Frozen CPU sampler audit. No optimization or action overrides."""
from collections import Counter, defaultdict
import json, pickle, random
import numpy as np
import torch
from . import speed_trial as s, KINDS, TERRAIN


def rng():
    return pickle.dumps((random.getstate(),np.random.get_state(),torch.get_rng_state().numpy()))


@torch.no_grad()
def measure(raw):
    arrays,stats = pickle.loads(raw)
    boards,info,edges,sizes,acts,logs,*_ = map(torch.from_numpy,arrays)
    groups = defaultdict(Counter)
    labels = []
    for row in stats["completed"]:
        labels.extend([(row["board"],row["version"])]*row["segment"]["steps"])
    if stats["segment"]:
        labels.extend([(s.carry["board"],stats["version"])]*stats["segment"]["steps"])
    assert len(labels)==len(acts)
    for i,e in enumerate(edges.split(sizes.tolist())):
        b = boards[i]
        c = groups["|".join(labels[i])]
        c["steps"] += 1
        sites = ((b[TERRAIN.index("b")]>0)&(b[9]>0)&(b[20]<0)).flatten()
        if not sites.any():
            continue
        c["occupied"] += 1
        mask = (e[:,0]==KINDS.index("attack")) & sites[e[:,3].clamp(max=224)]
        if mask.any():
            dist,_ = s.policy([(b,info[i],e)])
            assert torch.isclose(dist.logits[0,acts[i]],logs[i],atol=1e-5)
            c["eligible"] += 1
            c["mass"] += float(dist.probs[0,mask].sum())
            c["selected"] += int(mask[acts[i]])
    return groups


def main():
    root = s.train.OUT/"test82901"
    root.mkdir(exist_ok=False)
    for mode in (False,"pair"):
        s.init()
        s.lane.activate(0)
        weights = pickle.dumps(s.policy.state_dict())
        for block in range(80,100):
            raw = s.sample(0,block,weights,horizon=1024,seed_offset=82901,
                           vary=mode,late_k=True,gae_span=512)
            state = rng()
            groups = measure(raw)
            assert state==rng()
            with (root/f"{mode}-{block}.json").open("x") as f:
                json.dump(groups,f,allow_nan=False)
            print(mode,block,dict(groups),flush=True)
    print("TEST_COMPLETE")


if __name__=="__main__":
    main()
