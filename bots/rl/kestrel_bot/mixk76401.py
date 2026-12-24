"""Frozen paired native target sharpening, keeping type, actor and production probabilities."""
from itertools import product
from .mixk75901 import torch, hashlib, json, OUT, PATH, PIN, REF, load, duel, ordered, encode, play


def sharpen(edges, logits):
    k,_,src,_ = edges.T
    actor = k*226+src
    p = logits.double().softmax(-1)

    def mass(v):
        return v.new_zeros(int(actor.max())+1).scatter_add_(0,actor,v)[actor]

    # Within an actor and kind, square conditional probabilities and renormalize.
    total = mass(p)
    weights = (p/total).square()
    r = torch.where(k==0,p,total*(weights/mass(weights)))
    assert abs(r.sum().item()-1)<1e-8 and torch.allclose(mass(r),total,atol=1e-10)
    return r.float()


class SharpTargets:
    def __init__(self, net):
        self.net = net
        self.steps = 0
        self.tv = 0.

    @torch.no_grad()
    def act(self, game):
        state,options = encode(game)
        dist,value = self.net([state])
        sampler = torch.distributions.Categorical(probs=sharpen(state[2],dist.logits[0]))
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
    root = OUT/"test76401"
    root.mkdir(exist_ok=False)

    def job(seed,board,seat):
        base = duel(net,ref,seed,seat,16384,board)
        actor = SharpTargets(net)
        trial = duel(actor,ref,seed,seat,16384,board)
        assert actor.steps==trial["moves"][seat-1]
        return f"{seed}-{board}-{seat}.json",dict(base=base,trial=trial,board=board,
            path=PATH,reference=REF,mean_tv=actor.tv/actor.steps)

    jobs = list(product(range(76401,76409),("valley","forward","open"),(1,2)))
    for name,g in ordered(job,jobs,76401):
        with (root/name).open("x") as f:
            json.dump(g,f,allow_nan=False)
        print(name,g["base"]["result"],g["trial"]["result"],g["mean_tv"])
    print("TEST_COMPLETE")


if __name__=="__main__":
    run()
