"""Remote CPU inference only. Paired 15x15 valley pilot."""
import json
from multiprocessing import get_context
from time import perf_counter
import torch
from . import MerlinBot, Node, backup, encode
from bots.rl.kestrel_bot.speed_trial import ROOT, load, train


def game(job):
    seed,seat = job
    g,_ = train.setup(seed,seat,"self")
    bots = {p:MerlinBot(net,seed*10+p,budget=128 if p==seat else 0) for p in (1,2)}
    moves = [0,0]
    start = perf_counter()
    while not g.game_over and max(moves)<8192:
        p = g.current_player
        bots[p].act(g)
        moves[p-1] += 1
    b = bots[seat]
    return dict(seed=seed,seat=seat,result=train.outcome(g,seat),moves=moves,
                rounds=g.turn_number,reason=g.end_reason,seconds=round(perf_counter()-start,2),
                calls=b.calls,changed=b.changed,depth=b.depth,swaps=b.swaps)


@torch.inference_mode()
def check():
    g,_ = train.setup(115800,1,"self")
    root = Node(net,g)
    before = encode(g)[0],g.rng.getstate()
    bot = MerlinBot(net,11)
    bot.search(g,root)
    assert before[1] == g.rng.getstate()
    assert all(torch.equal(x,y) for x,y in zip(before[0],encode(g)[0]))
    a,b,c = [Node(net,g) for _ in range(3)]
    c.player = 2
    backup([(a,0),(b,0),(c,0)],2,0.5)
    assert [x.w[0] for x in (a,b,c)] == [-0.5,-0.5,0.5]
    print("CHECK",root.value,bot.depth,flush=True)


if __name__ == "__main__":
    torch.set_num_threads(1)
    net,step = load(ROOT+"step3241984.pt")
    assert step == 3241984
    check()
    jobs = [(s,p) for s in range(115801,115809) for p in (1,2)]
    with get_context("fork").Pool(4) as pool:
        for row in pool.imap_unordered(game,jobs):
            print(json.dumps(row),flush=True)
    print("COMPLETE")
