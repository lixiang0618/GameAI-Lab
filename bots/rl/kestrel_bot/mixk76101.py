"""Audit diagonal legal sets on cloned native positions and split probability TV."""
from copy import deepcopy
from collections import Counter
from . import encode
from .mixk75901 import diagonal, torch, hashlib, json, OUT, PATH, PIN, REF, load, duel, ordered


def audit(game):
    g = game.clone_for_search()
    g.grid = deepcopy(game.grid)
    g.grid.tiles = [list(row) for row in zip(*g.grid.tiles)]
    for row in g.grid.tiles:
        for t in row:
            t.x,t.y = t.y,t.x
    g.grid.structure_positions = [(t.x,t.y) for row in g.grid.tiles for t in row if t.is_capturable()]
    for u in g.units:
        u.x,u.y = u.y,u.x
        u.original_x,u.original_y = u.original_y,u.original_x
    g._invalidate_cache()
    actual,_ = encode(g)
    expected = diagonal(encode(game)[0])
    for a,b in zip(actual[:2],expected[:2]):
        assert torch.equal(a,b)
    def bag(x):
        return Counter(map(tuple,x.tolist()))
    assert bag(actual[2]) == bag(expected[2])
    return len(actual[2])


class Probe:
    def __init__(self, net):
        self.net = net
        self.rows = []
        self.audits = []

    @torch.no_grad()
    def act(self, game):
        if len(self.rows)%16==0:
            self.audits.append(audit(game))
        result = self.net.act(game)
        s = result[0]
        p,q = self.net([s,diagonal(s)])[0].probs
        k,t,x,y = s[2].T
        def tv(index):
            return torch.zeros(int(index.max())+1).scatter_add_(0,index,p-q).abs().sum().item()/2
        # Creation uses destination as factory, with recruit type resolved last.
        actor = k*226 + torch.where(k==0,y,x)
        target = actor*226+y
        self.rows.append([tv(k),tv(actor),tv(target),(p-q).abs().sum().item()/2])
        return result


def run():
    torch.set_num_threads(1)
    assert hashlib.sha256((OUT/PATH).read_bytes()).hexdigest()==PIN
    net,_ = load(PATH)
    ref,_ = load(REF)
    root = OUT/"test76101"
    root.mkdir(exist_ok=False)
    sources = sorted((OUT/"test75801").glob("*.json"))
    assert len(sources)==48

    def job(path):
        r = json.loads(path.read_text())
        actor = Probe(net)
        g = duel(actor,ref,r["seed"],r["seat"],512,r["board"])
        assert g["trace"]==r["base"]["trace"][:len(g["trace"])]
        return path.name, dict(rows=actor.rows,audits=actor.audits)

    for name,g in ordered(job,[(p,) for p in sources],76101):
        with (root/name).open("x") as f:
            json.dump(g,f,allow_nan=False)
        print(name,len(g["rows"]))
    print("TEST_COMPLETE")


if __name__=="__main__":
    run()
