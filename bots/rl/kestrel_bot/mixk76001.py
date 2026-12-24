"""Measure disagreement on unmodified native play, without sampling another action."""
import json
import hashlib
import torch
from . import KINDS
from .mixk75901 import diagonal, PATH, PIN, REF, OUT, load, duel, ordered


class Probe:
    def __init__(self, net):
        self.net = net
        self.rows = []

    @torch.no_grad()
    def act(self, game):
        result = self.net.act(game)
        state = result[0]
        other = diagonal(state)
        assert all(torch.equal(x,y) for x,y in zip(state,diagonal(other)))
        p,q = self.net([state,other])[0].probs
        kinds = state[2][:,0]
        delta = p-q
        grouped = torch.zeros(len(KINDS)).scatter_add_(0,kinds,delta)
        edge = float(delta.abs().sum())/2
        kind = float(grouped.abs().sum())/2
        assert kind <= edge + 1e-5
        self.rows.append((edge,kind,int(p.argmax()!=q.argmax())))
        return result


def run():
    torch.set_num_threads(1)
    assert hashlib.sha256((OUT/PATH).read_bytes()).hexdigest()==PIN
    net,_ = load(PATH)
    ref,steps = load(REF)
    assert steps==3241984
    sources = sorted((OUT/"test75801").glob("*.json"))
    assert len(sources)==48
    root = OUT/"test76001"
    root.mkdir(exist_ok=False)

    def job(path):
        r = json.loads(path.read_text())
        actor = Probe(net)
        g = duel(actor,ref,r["seed"],r["seat"],512,r["board"])
        assert g["trace"][:2]==r["base"]["trace"][:2]
        assert len(actor.rows)==g["moves"][r["seat"]-1]
        return path.name, dict(rows=actor.rows,trace=g["trace"][:2])

    for name,g in ordered(job,[(p,) for p in sources],76001):
        with (root/name).open("x") as f:
            json.dump(g,f,allow_nan=False)
        print(name,len(g["rows"]))
    print("TEST_COMPLETE")


if __name__=="__main__":
    run()
