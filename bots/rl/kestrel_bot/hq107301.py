"""Read policy probabilities on matched D361 decision states without changing actions."""
from .hq107101 import prefix, s, json, ordered, product, torch
from . import KINDS, encode


class Observer:
    def __init__(self, net, steps):
        self.net, self.steps, self.i, self.rows = net, steps, 0, []

    def act(self, g):
        state, slot, logp, value = result = self.net.act(g)
        if self.i in self.steps:
            edges = state[2]
            p = self.net([state])[0].probs[0]
            assert abs(float(p[slot].log())-logp)<1e-4
            target = self.steps[self.i]
            attack = edges[:,0]==KINDS.index("attack")
            hq = attack & (edges[:,3]==target)
            assert hq.any()
            retain = None
            if edges[slot,0]==KINDS.index("move") and (edges[hq,2]==edges[slot,2]).any():
                after = encode(g)[0][2]
                hits = (after[:,0]==KINDS.index("attack")) & (after[:,3]==target)
                retain = dict(mover=bool((after[hits,2]==edges[slot,3]).any()),
                              team=bool(hits.any()))
            self.rows.append(dict(retain=retain, step=self.i, hq=float(p[hq].sum()),
                other=float(p[attack & ~hq].sum()), chosen="hq" if hq[slot] else KINDS[int(edges[slot,0])],
                same_source=bool((edges[hq,2]==edges[slot,2]).any()), count=len(p)))
        self.i += 1
        return result


if __name__=="__main__":
    torch.set_num_threads(1)
    models = {}
    for key in ("credit78601","seat106401"):
        models[key],step = s.load(key+"/span512/step3569664.pt")
        assert step==3569664
    root = s.train.OUT/"test107301"
    root.mkdir(exist_ok=False)

    def job(seed,seat,name):
        file = f"{seed}-{seat}-{name}.json"
        before = json.loads((s.train.OUT/"test107001"/file).read_text())
        actions = json.loads((s.train.OUT/"test107101"/file).read_text())
        out = {}
        for k, events in actions.items():
            g,_ = s.train.setup(seed,seat,name)
            (pos,) = [y*15+x for x in range(15) for y in range(15)
                      if (t:=g.grid.get_tile(x,y)).type=="h" and t.player==seat]
            observer = Observer(models[k],{e[1]:pos if seat==1 else 224-pos for e in events})
            trace = prefix(observer,seed,seat,name)
            assert trace.pop("attacks")==events and trace==before[k]
            assert len(observer.rows)==len(events)
            out[k] = observer.rows
        return file, out

    jobs = product(range(107001,107065),(1,2),("K","B"))
    for name,row in ordered(job,jobs,107301):
        with (root/name).open("x") as f:
            json.dump(row,f,allow_nan=False)
        print(name,flush=True)
    print("TEST_COMPLETE")
