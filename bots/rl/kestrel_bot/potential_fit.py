"""Fit and freeze a small odd neural regressor on complete historical games."""
import json
import torch
from torch import nn
from .potentials import NAMES, manual
from .train import OUT, REV, check


class OutcomeNet(nn.Sequential):
    """An odd map: swapping players negates the score exactly."""
    def __init__(self):
        super().__init__(nn.Linear(len(NAMES),8,bias=False),nn.Tanh(),
                         nn.Linear(8,1,bias=False),nn.Tanh())


def read_games(root):
    games=[json.loads(p.read_text()) for p in sorted(root.glob("game-*.json"))]
    keys={(g["seed"],g["seat"]) for g in games}
    expected={(s,p) for s in range(63101,63119) for p in (1,2)}
    if keys!=expected or len(games)!=len(keys):
        raise ValueError("Require all 18 paired seeds")
    for g in games:
        if (g["rev"]!=REV or tuple(g["names"])!=NAMES
            or g["split"]!=("train" if g["seed"]<63113 else "test")
            or g["result"] not in (-1,0,1,None)):
            raise ValueError("Incompatible labels or split")
    return games


def arrays(games,device):
    # Equal total weight per completed game, regardless of duration.
    xs,ys,ws=[],[],[]
    for g in games:
        if g["result"] is None:
            continue
        n=len(g["frames"])
        xs.extend(f[1:] for f in g["frames"])
        ys.extend([g["result"]]*n)
        ws.extend([1./n]*n)
    if not xs:
        raise ValueError("No completed matches")
    return tuple(torch.tensor(v,dtype=torch.float32,device=device) for v in (xs,ys,ws))


def calibrate(games):
    """Choose the scale on train only; keep the hand-designed ordering."""
    x,y,w=arrays(games,"cpu")
    m=torch.tensor([manual(v) for v in x.tolist()])
    scales=torch.linspace(0.,25.,251)
    errors=((torch.tanh(scales[:,None]*m)-y).square()*w).sum(1)
    return float(scales[errors.argmin()])


@torch.no_grad()
def scores(net,games,scale):
    out={}
    for part in ("all","first_half","second_half"):
        data=[]
        for g in games:
            if g["result"] is None:
                continue
            frames=g["frames"]
            mid=(len(frames)+1)//2
            subset={"all":frames,"first_half":frames[:mid],"second_half":frames[mid:]}[part]
            if subset:
                data.append(dict(g,frames=subset))
        x,y,w=arrays(data,"cpu")
        out[part]={"games":len(data),"frames":len(y)}
        m=torch.tensor([manual(v) for v in x.tolist()])
        for name,p in [("zero",torch.zeros_like(y)),("manual",m),
                       ("rescaled_manual",torch.tanh(scale*m)),
                       ("learned",net(x).flatten())]:
            out[part][name]=float(((p-y).square()*w).sum()/w.sum())
    return out


def main():
    root=OUT/"potential_v1"
    games=read_games(root)
    torch.set_num_threads(1)
    torch.manual_seed(7041)
    if not torch.cuda.is_available():
        raise RuntimeError("Remote CUDA required")
    check()
    train=[g for g in games if g["split"]=="train"]
    test=[g for g in games if g["split"]=="test"]
    x,y,w=arrays(train,"cuda")
    if torch.any(x[:,NAMES.index("production")]!=0):
        raise ValueError("V1 masks production. Use a new model version for changed data.")
    net=OutcomeNet().cuda()
    optimizer=torch.optim.AdamW(net.parameters(),lr=.02,weight_decay=.01)
    for epoch in range(200):
        pred=net(x).flatten()
        loss=((pred-y).square()*w).sum()/w.sum()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    check()
    net.cpu().eval()
    scale=calibrate(train)
    report=dict(device=torch.cuda.get_device_name(),rev=REV,scale=scale,
                train=scores(net,train,scale),test=scores(net,test,scale),
                excluded=[(g["seed"],g["seat"]) for g in games if g["result"] is None])
    with (root/"outcome.pt").open("xb") as f:
        torch.save(dict(model=net.state_dict(),rev=REV,names=NAMES),f)
    with (root/"scores.json").open("x") as f:
        json.dump(report,f,indent=2)
    print(json.dumps(report),flush=True)


if __name__=="__main__":
    main()
