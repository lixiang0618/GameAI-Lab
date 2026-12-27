"""Probe same-source destinations on isolated copies at the last missed chance."""
from copy import deepcopy
from .hq107101 import prefix, s, json, ordered, product, torch
from . import KINDS, encode, play


class Probe:
    def __init__(self, net, step, target):
        self.net, self.step, self.target = net, step, target
        self.index, self.row = 0, None

    def act(self, g):
        before = deepcopy(g) if self.index == self.step else None
        self.index += 1
        result = self.net.act(g)
        if before is None:
            return result
        state, slot, _, _ = result
        edges = state[2]
        p = self.net([state])[0].probs[0]
        assert edges[slot,0] == KINDS.index("move")
        mask = (edges[:,0]==KINDS.index("move")) & (edges[:,2]==edges[slot,2])
        moves = mask.nonzero().flatten().tolist()
        keep = []
        for i in moves:
            alt = deepcopy(before)
            features, options = encode(alt)
            assert torch.equal(features[2], edges)
            play(alt,options[i])
            after = encode(alt)[0][2]
            if ((after[:,0]==KINDS.index("attack")) & (after[:,3]==self.target)
                    & (after[:,2]==edges[i,3])).any():
                keep.append(i)
        assert slot not in keep
        self.row = dict(n=len(moves), keep=len(keep), mass=float(p[keep].sum()),
                        move=float(p[mask].sum()), step=self.step)
        return result


if __name__=="__main__":
    torch.set_num_threads(1)
    models = {}
    for key in ("credit78601","seat106401"):
        models[key],step = s.load(key+"/span512/step3569664.pt")
        assert step==3569664
    root = s.train.OUT/"test107401"
    root.mkdir(exist_ok=False)

    def job(seed,seat,name):
        file = f"{seed}-{seat}-{name}.json"
        def read(tag):
            return json.loads((s.train.OUT/f"test{tag}"/file).read_text())
        before,actions,prior = map(read,(107001,107101,107301))
        out = {}
        for k, events in actions.items():
            first = [e for e in events if e[0]==events[0][0]]
            last = prior[k][len(first)-1]
            if any(e[3] for e in first) or last["retain"] is None:
                continue
            g,_ = s.train.setup(seed,seat,name)
            (pos,) = [y*15+x for x in range(15) for y in range(15)
                      if (t:=g.grid.get_tile(x,y)).type=="h" and t.player==seat]
            probe = Probe(models[k],last["step"],pos if seat==1 else 224-pos)
            trace = prefix(probe,seed,seat,name)
            assert trace.pop("attacks")==events and trace==before[k] and probe.row
            out[k] = probe.row
        return file,out

    jobs = product(range(107001,107065),(1,2),("K","B"))
    for name,row in ordered(job,jobs,107401):
        with (root/name).open("x") as f:
            json.dump(row,f,allow_nan=False)
        print(name,flush=True)
    print("TEST_COMPLETE")
