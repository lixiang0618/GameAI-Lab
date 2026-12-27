"""Same-policy valley prefixes matched to D353. One observation per seed and policy."""
from .history104601 import s, torch, random, np, json, ordered


@torch.no_grad()
def prefix(net, seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    g, _ = s.train.setup(seed, 1, "self", s.train.VALLEY)
    moves = [0, 0]
    marks = {}
    while not g.game_over and max(moves) < 1024:
        p = g.current_player
        net.act(g)
        moves[p-1] += 1
        n = max(moves)
        if n in (256, 512, 1024) and str(n) not in marks:
            marks[str(n)] = dict(moves=moves.copy(), **s.train.position_stats(g, 1))
    return dict(marks=marks, terminal=g.game_over)


if __name__ == "__main__":
    torch.set_num_threads(1)
    models = {}
    for step in (3323904, 3241984):
        net, actual = s.load(s.ROOT+f"step{step}.pt")
        assert actual == step
        models[str(step)] = net

    def job(seed):
        return f"{seed}.json", {key:prefix(net,seed) for key,net in models.items()}

    root = s.train.OUT/"test106701"
    root.mkdir(exist_ok=False)
    jobs = [(i+j,) for j in range(64) for i in (104701,106101)]
    for name, row in ordered(job,jobs,106701):
        with (root/name).open("x") as f:
            json.dump(row,f,allow_nan=False)
        print(name,flush=True)
    print("TEST_COMPLETE")
