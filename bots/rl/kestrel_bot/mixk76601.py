"""Counterfactual only: replace the first sampled attack once, using native alternatives."""
from .mixk75901 import torch, hashlib, json, OUT, PATH, PIN, REF, load, duel, ordered, encode, play
from . import KINDS


class Delay:
    def __init__(self,net):
        self.net = net
        self.change = None

    @torch.no_grad()
    def act(self,g):
        if self.change is not None:
            return self.net.act(g)
        state,options = encode(g)
        dist,value = self.net([state])
        slot = dist.sample().item()
        if options[slot].kind=="attack":
            allowed = state[2][:,0]!=KINDS.index("attack")
            other = torch.distributions.Categorical(logits=dist.logits[0].masked_fill(~allowed,-torch.inf))
            # Preserve the original subsequent torch random stream.
            with torch.random.fork_rng(devices=[]):
                slot = other.sample().item()
            self.change = dict(turn=g.turn_number,alternative=options[slot].kind,
                               mass=dist.probs[0,allowed].sum().item())
        play(g,options[slot])


def run():
    torch.set_num_threads(1)
    assert hashlib.sha256((OUT/PATH).read_bytes()).hexdigest()==PIN
    net,_ = load(PATH)
    ref,steps = load(REF)
    assert steps==3241984
    root = OUT/"test76601"
    root.mkdir(exist_ok=False)
    sources = []
    for path in sorted((OUT/"test76501").glob("*.json")):
        r = json.loads(path.read_text())
        first = next(e for e in r["events"] if e["action"]=="attack")
        if first["side"]==r["seat"]:
            sources.append((path,first["rounds"]))
    assert len(sources)==67

    def job(path,turn):
        seed,board,seat = path.stem.split("-")
        actor = Delay(net)
        trial = duel(actor,ref,int(seed),int(seat),16384,board)
        assert actor.change["turn"]==turn and actor.change["alternative"]!="attack"
        return path.name,dict(trial=trial,change=actor.change)

    for name,g in ordered(job,sources,76601):
        with (root/name).open("x") as f:
            json.dump(g,f,allow_nan=False)
        print(name,g["trial"]["result"],g["change"])
    print("TEST_COMPLETE")


if __name__=="__main__":
    run()
