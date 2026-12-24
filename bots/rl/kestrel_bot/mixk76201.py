"""Frozen paired actor-only intervention, keeping native type and target conditionals."""
from itertools import product
from .mixk75901 import diagonal, torch, hashlib, json, OUT, PATH, PIN, REF, load, duel, ordered, encode, play


def mix(edges, logits):
    k,_,src,dst = edges.T
    actor = k*226 + torch.where(k==0,dst,src)
    p,q = logits.double().softmax(-1)

    def mass(v,index):
        return v.new_zeros(int(index.max())+1).scatter_add_(0,index,v)[index]

    pk,qk = mass(p,k),mass(q,k)
    pa,qa = mass(p,actor),mass(q,actor)
    native = p/pa
    r = pk * (pa/pk + qa/qk) * .5 * native
    assert abs(r.sum().item()-1)<1e-8
    assert torch.allclose(mass(r,k),pk,atol=1e-10)
    assert torch.allclose(r/mass(r,actor),native,atol=1e-10)
    return r.float()


class ActorMix:
    def __init__(self, net):
        self.net = net
        self.steps = 0
        self.tv = 0.

    @torch.no_grad()
    def act(self, game):
        state,options = encode(game)
        dist,value = self.net([state,diagonal(state)])
        sampler = torch.distributions.Categorical(probs=mix(state[2],dist.logits))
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
    root = OUT/"test76201"
    root.mkdir(exist_ok=False)

    def job(seed,board,seat):
        base = duel(net,ref,seed,seat,16384,board)
        actor = ActorMix(net)
        trial = duel(actor,ref,seed,seat,16384,board)
        assert actor.steps==trial["moves"][seat-1]
        return f"{seed}-{board}-{seat}.json",dict(base=base,trial=trial,board=board,
            path=PATH,reference=REF,mean_tv=actor.tv/actor.steps)

    jobs = list(product(range(76201,76209),("valley","forward","open"),(1,2)))
    for name,g in ordered(job,jobs,76201):
        with (root/name).open("x") as f:
            json.dump(g,f,allow_nan=False)
        print(name,g["base"]["result"],g["trial"]["result"],g["mean_tv"])
    print("TEST_COMPLETE")


if __name__=="__main__":
    run()
