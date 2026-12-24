"""Average policy probabilities over the native and diagonal views of legal edges."""
import hashlib
import json
import torch
from . import SIZE, encode, play
from .mixk74701 import REF, PATH, PIN, OUT, load, duel, ordered


def diagonal(state):
    board, info, edges = state
    other = board.transpose(-1,-2).contiguous()
    other[36:38] = other[36:38].flip(0)
    other[40:42] = board[40:42]
    mapped = edges.clone()
    coords = mapped[:,2:4]
    valid = (coords>=0) & (coords<SIZE*SIZE)
    idx = coords[valid]
    coords[valid] = (idx % SIZE)*SIZE + idx//SIZE
    return other, info, mapped


class Ensemble:
    def __init__(self, net):
        self.net = net
        self.steps = 0
        self.tv = 0.

    @torch.no_grad()
    def act(self, game):
        state, options = encode(game)
        other = diagonal(state)
        if self.steps == 0:
            assert all(torch.equal(x,y) for x,y in zip(state,diagonal(other)))
        dist, value = self.net([state,other])
        p,q = dist.probs
        self.tv += float((p-q).abs().sum())/2
        self.steps += 1
        sampler = torch.distributions.Categorical(probs=(p+q)/2)
        slot = sampler.sample()
        play(game, options[slot.item()])
        return state, slot.item(), sampler.log_prob(slot).item(), value.mean().item()


def run():
    torch.set_num_threads(1)
    assert hashlib.sha256((OUT/PATH).read_bytes()).hexdigest()==PIN
    net,_ = load(PATH)
    ref,steps = load(REF)
    assert steps == 3241984
    root = OUT/"test75901"
    root.mkdir(exist_ok=False)
    sources = sorted((OUT/"test75801").glob("*.json"))
    assert len(sources)==48

    def job(path):
        r = json.loads(path.read_text())
        assert r["path"]==PATH and r["reference"]==REF
        actor = Ensemble(net)
        game = duel(actor,ref,r["seed"],r["seat"],16384,r["board"])
        assert actor.steps==game["moves"][r["seat"]-1]
        return path.name, dict(game,board=r["board"],path=PATH,reference=REF,
                               mean_tv=actor.tv/actor.steps)

    for name,g in ordered(job,[(p,) for p in sources],75901):
        with (root/name).open("x") as f:
            json.dump(g,f,allow_nan=False)
        print(name,g["result"],g["moves"],g["mean_tv"],flush=True)
    print("TEST_COMPLETE")


if __name__=="__main__":
    run()
