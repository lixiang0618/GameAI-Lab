"""Prospective paired experiment on all openings. No post-outcome selection."""
from .factory82201 import OUT, torch, json, load, match, SOURCE, PIN, audit, hashlib, KINDS, encode, play
from . import TERRAIN
from .eval_pool import ordered
from itertools import product


class FirstOpportunity:
    def __init__(self,net):
        self.net = net
        self.event = None

    def act(self,g):
        if self.event is not None or g.turn_number>=18:
            return self.net.act(g)
        state,edges = encode(g)
        b,_,idx = state
        sites = ((b[TERRAIN.index("b")]>0) & (b[9]>0) & (b[20]<0)).flatten()
        mask = (idx[:,0]==KINDS.index("attack")) & sites[idx[:,3].clamp(max=224)]
        if not mask.any():
            return self.net.act(g)
        with torch.no_grad():
            dist,value = self.net([state])
            sampled = dist.sample().item()
            slot = sampled if mask[sampled] else dist.logits[0].masked_fill(~mask,-torch.inf).argmax().item()
        self.event = dict(turn=g.turn_number,changed=sampled!=slot,action=idx[slot].tolist())
        play(g,edges[slot])
        return state,slot,float(dist.logits[0,slot]),value.item()


def main(first=82301):
    torch.set_num_threads(1)
    parent = (SOURCE/"step3323904.pt").relative_to(OUT).as_posix()
    models = {}
    for path,pin in {parent:PIN,**audit(OUT)}.items():
        assert hashlib.sha256((OUT/path).read_bytes()).hexdigest()==pin
        models[path] = load(path)[0]
    root = OUT/f"test{first}"
    root.mkdir(exist_ok=False)

    def job(seed,seat):
        pairs = {}
        for path,net in models.items():
            probe = FirstOpportunity(net)
            runs = [match(p,"K",seed,seat,16384,"forward") for p in (net,probe)]
            if not probe.event or not probe.event["changed"]:
                assert all(v==runs[1][k] for k,v in runs[0].items() if k!="seconds")
            pairs[path] = dict(event=probe.event,runs=runs)
        return f"{seed}-{seat}.json",pairs

    for name,pairs in ordered(job,product(range(first,first+32),(1,2)),first):
        with (root/name).open("x") as f:
            json.dump(pairs,f,allow_nan=False)
        print(name,flush=True)
    print("TEST_COMPLETE")


if __name__=="__main__":
    import sys
    main(*map(int, sys.argv[1:]))
