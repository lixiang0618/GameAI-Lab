"""K-only training diagnostics. Collect first friendly decision per turn, no interventions."""
from .hq107101 import s, torch, random, np, json, ordered, product
from . import encode, TERRAIN

@torch.no_grad()
def collect(net, seed, seat):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    g, enemy = s.train.setup(seed,seat,"K")
    s.train.respond(g,seat,enemy)
    rows = []
    while not g.game_over and g.turn_number <= 30:
        (board, info, _), _ = encode(g)
        mask = (board[TERRAIN.index("h")]>0) & (board[9]>0)
        assert int(mask.sum()) == 1
        y,x = mask.nonzero()[0].tolist()
        enemies = (board[20]<0).nonzero()
        distance = int((enemies-torch.tensor([y,x])).abs().sum(1).min()) if len(enemies) else 99
        features = net.cnn(board[None]).flatten(2).transpose(1,2)
        ctx = net.context(torch.cat([features.mean(1),features.amax(1),info[None]],1))
        rows.append(dict(turn=g.turn_number, distance=distance, ctx=ctx[0].tolist(),
                         local=features[0,y*15+x].tolist(), value=float(net.critic(ctx).item())))
        net.turn(g)
        s.train.respond(g,seat,enemy)
    return rows


if __name__=="__main__":
    torch.set_num_threads(1)
    net,step = s.load("credit78601/span512/step3569664.pt")
    assert step==3569664
    root = s.train.OUT/"test107502"
    root.mkdir(exist_ok=False)

    def job(seed,seat):
        return f"{seed}-{seat}.json",collect(net,seed,seat)

    for name,row in ordered(job,product(range(1300001,1300257),(1,2)),107502):
        with (root/name).open("x") as f:
            json.dump(row,f,allow_nan=False)
        print(name,flush=True)
    print("TEST_COMPLETE")
