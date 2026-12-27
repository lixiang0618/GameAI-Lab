"""Fixed linear probes of frozen representations, K only. No policy updates."""
from pathlib import Path
import json
import torch
from torch.nn.functional import binary_cross_entropy_with_logits

root = Path("outputs/kestrel")
assert torch.cuda.is_available()
torch.manual_seed(366)
out = root/"probe107601"
out.mkdir(exist_ok=False)
rows = []
for seed in range(1300001,1300257):
    for seat in (1,2):
        games = json.loads((root/"test107502"/f"{seed}-{seat}.json").read_text())
        assert games
        for g in games:
            rows.append(dict(seed=seed,seat=seat,**g))
train = torch.tensor([r["seed"]<=1300192 for r in rows],device="cuda")
d = torch.tensor([r["distance"] for r in rows],device="cuda")
y = (d==0).float()
for split in (train,~train):
    ids = [rows[i] for i in (split & (d==0)).nonzero().flatten().tolist()]
    print("frames, positives, games, seeds",int(split.sum()),len(ids),
          len({(r["seed"],r["seat"]) for r in ids}),len({r["seed"] for r in ids}))
preds = [dict(seed=r["seed"],seat=r["seat"],turn=r["turn"],distance=r["distance"])
         for r in rows if r["seed"]>1300192]
for name in ("ctx","local","both"):
    x = torch.tensor([r["ctx"]+r["local"] if name=="both" else r[name] for r in rows],device="cuda")
    mu = x[train].mean(0)
    sd = x[train].std(0).clamp_min(1e-5)
    x = (x-mu)/sd
    net = torch.nn.Linear(x.shape[1],1,device="cuda")
    opt = torch.optim.Adam(net.parameters(),lr=.03,weight_decay=.001)
    target = y[train]
    weight = (1-target).sum()/target.sum()
    features = x[train]
    for _ in range(300):
        opt.zero_grad()
        loss = binary_cross_entropy_with_logits(net(features).flatten(),target,pos_weight=weight)
        loss.backward()
        opt.step()
    score = net(x).detach().flatten()
    assert score.isfinite().all()
    torch.save(dict(model=net.state_dict(),mu=mu,sd=sd),out/f"{name}.pt")
    for r,v in zip(preds,score[~train].tolist()):
        r[name] = v
    pos = score[~train & (d==0)]
    for limit in (100,2):
        neg = score[~train & (d>0) & (d<=limit)]
        gaps = pos[:,None]-neg
        print(name,limit,"AUC",float(((gaps>0).float()+.5*(gaps==0)).mean()),
              "TP FN FP TN",int((pos>=0).sum()),int((pos<0).sum()),int((neg>=0).sum()),int((neg<0).sum()))
(out/"predictions.json").write_text(json.dumps(preds,allow_nan=False))
print("PROBE_COMPLETE",score.device)
