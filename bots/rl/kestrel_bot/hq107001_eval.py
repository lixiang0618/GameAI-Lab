"""Frozen evaluation of actual HQ occupation, never used by the learner."""
from itertools import product
from .history104601 import s, torch, random, np, json, ordered


@torch.no_grad()
def prefix(net, seed, seat, name, detail=False, extend=False):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    g, enemy = s.train.setup(seed, seat, name)
    (x,y), = [(i,j) for i in range(15) for j in range(15)
              if (t:=g.grid.get_tile(i,j)).type=="h" and t.player==seat]
    s.train.respond(g,seat,enemy)
    turns = []
    previous = None
    steps = 0
    while not g.game_over and g.turn_number <= 30:
        if previous != g.turn_number:
            previous = g.turn_number
            dist = lambda u: abs(u.x-x)+abs(u.y-y)
            turns.append(dict(enemy=min((dist(u) for u in g.units if u.player!=seat),default=99),
                              own=min((dist(u) for u in g.units if u.player==seat),default=99),
                              steps=steps, **s.train.position_stats(g,seat)))
            if detail:
                turns[-1]["durability"] = g.grid.get_tile(x,y).health
        net.act(g)
        steps += 1
        s.train.respond(g,seat,enemy)
    if extend:
        while not g.game_over and steps < 8192:
            net.act(g)
            steps += 1
            s.train.respond(g,seat,enemy)
    return dict(turns=turns, reason=g.end_reason if g.game_over else "cut",
                result=s.train.outcome(g,seat), steps=steps)


if __name__=="__main__":
    torch.set_num_threads(1)
    models = {}
    for key in ("credit78601","seat106401"):
        models[key],step = s.load(key+"/span512/step3569664.pt")
        assert step==3569664
    root = s.train.OUT/"test107001"
    root.mkdir(exist_ok=False)

    def job(seed,seat,name):
        return f"{seed}-{seat}-{name}.json",{k:prefix(net,seed,seat,name) for k,net in models.items()}

    jobs = product(range(107001,107065),(1,2),("K","B"))
    for name,row in ordered(job,jobs,107001):
        with (root/name).open("x") as f:
            json.dump(row,f,allow_nan=False)
        print(name,flush=True)
    print("TEST_COMPLETE")
