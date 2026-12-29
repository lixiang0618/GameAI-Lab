"""One CUDA policy/value update cycle, no PPO losses or bootstrapped labels."""
from hashlib import sha256
import json
import torch
from .game import PARENT,OUT,load,train


def samples(seed):
    ck = torch.load(OUT/f"{seed}.pt",map_location="cpu",weights_only=True)
    r = ck["row"]
    assert r["seed"] == seed and r["seat"] == 0 and r["result"] != "open"
    assert r["result"] == {1:"win",2:"loss",None:"draw"}[r["winner"]]
    assert r["stats"]["replies"] > 0
    data = []
    for state,i,p in ck["data"]:
        assert 0 <= i < len(state[2]) and int(state[1][-1]) == int(p==1)
        z = 0 if r["winner"] is None else (1 if p == r["winner"] else -1)
        data.append((state,i,z))
    return data


def loss(net,batch):
    states,idx,z = zip(*batch)
    dist,v = net(states)
    policy = -dist.log_prob(torch.tensor(idx,device=v.device)).mean()
    value = ((v/2-v.new_tensor(z))**2).mean()
    return torch.stack([policy,value])


@torch.no_grad()
def measure(net,data):
    return torch.stack([loss(net,data[i:i+32]) for i in range(0,len(data),32)]).mean(0).tolist()


def fit():
    assert torch.cuda.is_available() and not (OUT/"model.pt").exists()
    torch.set_num_threads(1)
    torch.manual_seed(115901)
    seeds = []
    for s in range(115901,115905):
        rows = [json.loads(line) for line in (OUT/f"{s}.log").read_text().splitlines()
                if line.startswith("{")]
        assert len(rows)==1 and rows[0]["seed"]==s
        if rows[0]["result"] != "open":
            seeds.append(s)
    assert len(seeds)>=2, "need two finished games"
    data = [item for s in seeds[:-1] for item in samples(s)]
    val = samples(seeds[-1])
    net,step = load(PARENT)
    net.cuda().train()
    opt = torch.optim.Adam(net.parameters(),lr=3e-5)
    print("CUDA",torch.cuda.get_device_name(),seeds,"holdout",seeds[-1],len(data),len(val))
    print("before",measure(net,data),measure(net,val))
    order = torch.randperm(len(data)).tolist()
    steps = 0
    for i in range(0,len(data),32):
        opt.zero_grad(set_to_none=True)
        terms = loss(net,[data[j] for j in order[i:i+32]])
        terms.sum().backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        steps += 1
    print("after",measure(net,data),measure(net,val))
    assert all(torch.isfinite(p).all() for p in net.parameters())
    tmp = OUT/"new.tmp"
    torch.save(dict(model=net.state_dict(),optimizer=opt.state_dict(),parent=PARENT,
                    parent_sha=sha256((train.OUT/PARENT).read_bytes()).hexdigest(),
                    steps=steps,rev=train.REV,train_seeds=seeds[:-1],heldout=seeds[-1]),tmp)
    tmp.replace(OUT/"model.pt")
    print("COMPLETE",steps)


if __name__ == "__main__":
    fit()
