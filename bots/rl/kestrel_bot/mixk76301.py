"""Isolate destination choices using frozen test76201 controls."""
from .mixk75901 import diagonal, torch, hashlib, json, OUT, PATH, PIN, REF, load, duel, ordered, encode, play


def targets(edges, logits):
    k,_,src,_ = edges.T
    actor = k*226+src
    p,q = logits.double().softmax(-1)

    def mass(v):
        return v.new_zeros(int(actor.max())+1).scatter_add_(0,actor,v)[actor]

    # Keep production, including factory and recruit choice, exactly native.
    r = torch.where(k==0,p,.5*(p+mass(p)*(q/mass(q))))
    assert abs(r.sum().item()-1)<1e-8 and torch.allclose(mass(r),mass(p),atol=1e-10)
    return r.float()


class TargetMix:
    def __init__(self,net):
        self.net = net
        self.steps = 0
        self.tv = 0.

    @torch.no_grad()
    def act(self,game):
        state,options = encode(game)
        dist,value = self.net([state,diagonal(state)])
        sampler = torch.distributions.Categorical(probs=targets(state[2],dist.logits))
        self.tv += (dist.probs[0]-sampler.probs).abs().sum().item()/2
        self.steps += 1
        slot = sampler.sample()
        play(game,options[slot.item()])
        return state,slot.item(),sampler.log_prob(slot).item(),value[0].item()


def run():
    torch.set_num_threads(1)
    assert hashlib.sha256((OUT/PATH).read_bytes()).hexdigest()==PIN
    net,_ = load(PATH)
    ref,steps = load(REF)
    assert steps==3241984
    sources = sorted((OUT/"test76201").glob("*.json"))
    assert len(sources)==48
    root = OUT/"test76301"
    root.mkdir(exist_ok=False)

    def job(path):
        r = json.loads(path.read_text())
        assert r["path"]==PATH and r["reference"]==REF
        base = r["base"]
        actor = TargetMix(net)
        trial = duel(actor,ref,base["seed"],base["seat"],16384,r["board"])
        assert actor.steps==trial["moves"][base["seat"]-1]
        return path.name,dict(r,trial=trial,mean_tv=actor.tv/actor.steps)

    for name,g in ordered(job,[(p,) for p in sources],76301):
        with (root/name).open("x") as f:
            json.dump(g,f,allow_nan=False)
        print(name,g["base"]["result"],g["trial"]["result"],g["mean_tv"])
    print("TEST_COMPLETE")


if __name__=="__main__":
    run()
