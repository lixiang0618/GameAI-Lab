"""Matched generic attack at the identical factory trigger."""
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
            slot = sampled if mask[sampled] else dist.logits[0].masked_fill(idx[:,0]!=KINDS.index("attack"),-torch.inf).argmax().item()
        self.event = dict(turn=g.turn_number,changed=sampled!=slot,action=idx[slot].tolist())
        play(g,edges[slot])
        return state,slot,float(dist.logits[0,slot]),value.item()


def main(first=82601):
    torch.set_num_threads(1)
    parent = (SOURCE/"step3323904.pt").relative_to(OUT).as_posix()
    models = {}
    for path,pin in {parent:PIN,**audit(OUT)}.items():
        assert hashlib.sha256((OUT/path).read_bytes()).hexdigest()==pin
        models[path] = load(path)[0]
    root = OUT/f"test{first}"
    root.mkdir(exist_ok=False)

    def job(file):
        seed,seat = map(int,file.stem.split("-"))
        records = {}
        for path,p in json.loads(file.read_text()).items():
            if not p["event"] or not p["event"]["changed"]:
                continue
            probe = FirstOpportunity(models[path])
            g = match(probe,"K",seed,seat,16384,"forward")
            assert probe.event["turn"]==p["event"]["turn"]
            same = probe.event["action"]==p["event"]["action"]
            if same:
                assert all(v==p["runs"][1][k] for k,v in json.loads(json.dumps(g)).items() if k!="seconds")
            records[path] = dict(event=probe.event,same=same,game=g)
        return file.name,records

    jobs = [(p,) for batch in (82301,82401) for p in sorted((OUT/f"test{batch}").glob("*.json"))]
    assert len(jobs)==128
    for name,pairs in ordered(job,jobs,first):
        with (root/name).open("x") as f:
            json.dump(pairs,f,allow_nan=False)
        print(name,flush=True)
    print("TEST_COMPLETE")


if __name__=="__main__":
    import sys
    main(*map(int, sys.argv[1:]))
