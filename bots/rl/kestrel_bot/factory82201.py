"""Offline first missed factory attack versus archived frozen policy."""
from .factory82101 import OUT, torch, json, load, match, SOURCE, PIN, audit, hashlib, KINDS
from .factory82101_review import episodes
from . import encode, play


class Intervention:
    def __init__(self,net,t,site):
        self.net,self.t,self.site = net,t,int(site)
        self.action = None

    def act(self,g):
        if self.action is None and g.turn_number==self.t:
            state,options = encode(g)
            edges = state[2]
            mask = (edges[:,0]==KINDS.index("attack")) & (edges[:,3]==self.site)
            if mask.any():
                with torch.no_grad():
                    dist,value = self.net([state])
                    sampled = dist.sample().item()
                    assert not mask[sampled]
                    slot = dist.logits[0].masked_fill(~mask,-torch.inf).argmax().item()
                self.action = edges[slot].tolist()
                play(g,options[slot])
                return state,slot,float(dist.logits[0,slot]),value.item()
        return self.net.act(g)


def main():
    torch.set_num_threads(1)
    pins = {(SOURCE/"step3323904.pt").relative_to(OUT).as_posix():PIN, **audit(OUT)}
    models = {}
    for path,pin in pins.items():
        assert hashlib.sha256((OUT/path).read_bytes()).hexdigest()==pin
        models[path] = load(path)[0]
    root = OUT/"test82201"
    root.mkdir(exist_ok=False)
    for file in sorted((OUT/"test82101").glob("*.json")):
        data = json.loads(file.read_text())
        for site,status,active in episodes(data["events"]):
            t,r = active[0]
            if not r["offered"] or r["attacked"]:
                continue
            seed,_,seat = file.name.split("-")[:3]
            net = models[data["path"]]
            policy = Intervention(net,t,site)
            runs = [match(p,"K",int(seed),int(seat),16384,"forward") for p in (net,policy)]
            assert policy.action and runs[0]["result"]==data["result"]
            old = OUT/f"test{int(seed)//100*100+1}"/data["source"]
            ref = json.loads(old.read_text())["games"][data["path"]]
            for k,v in json.loads(json.dumps(runs[0])).items():
                if k!="seconds":
                    assert ref[k]==v,k
            with (root/f"{site}-{file.name}").open("x") as f:
                json.dump(dict(status=status,action=policy.action,runs=runs),f,allow_nan=False)
            print(file.name,status,*(g["result"] for g in runs),flush=True)
    print("TEST_COMPLETE")


if __name__=="__main__":
    main()
