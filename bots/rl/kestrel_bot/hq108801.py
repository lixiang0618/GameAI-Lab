"""Measure frozen critic at first contact and 512 decisions later."""
from .hq107001_eval import s, torch, ordered, json, random, np


@torch.no_grad()
def job(stem, key, game):
    seed, seat, name = stem.split("-")
    seed, seat = int(seed), int(seat)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    g, enemy = s.train.setup(seed, seat, name)
    s.train.respond(g, seat, enemy)
    net = models[key]
    turns = {t["steps"]: t for t in game["turns"]}
    start = next(t["steps"] for t in game["turns"] if t["enemy"] == 0)
    values = []
    for i in range(min(game["steps"], start + 513)):
        assert not g.game_over
        if i in turns:
            t = turns[i]
            assert all(t[k] == v for k, v in s.train.position_stats(g, seat).items())
        _, _, _, value = net.act(g)
        if i >= start:
            values.append(value)
        s.train.respond(g, seat, enemy)
    if game["steps"] <= start + 513:
        assert g.game_over and g.end_reason == game["reason"] and s.train.outcome(g, seat) == game["result"]
    return f"{stem}-{key}.json", dict(start=start, values=values, result=game["result"], steps=game["steps"])


if __name__ == "__main__":
    torch.set_num_threads(1)
    models = {}
    for key in ("hq107701", "hq108101"):
        models[key], step = s.load(key + "/span512/step3569664.pt")
        assert step == 3569664
    root = s.train.OUT / "test108801"
    root.mkdir(exist_ok=False)
    jobs = []
    for path in sorted((s.train.OUT / "test108601").glob("*.json")):
        for key, game in json.loads(path.read_text()).items():
            if any(t["enemy"] == 0 for t in game["turns"]):
                if game["reason"] == "cut":
                    game = json.loads((s.train.OUT / "test108701" / f"{path.stem}-{key}.json").read_text())
                jobs.append((path.stem, key, game))
    assert len(jobs) == 111
    for name, row in ordered(job, jobs, 108801):
        with (root / name).open("x") as f:
            json.dump(row, f, allow_nan=False)
        print(name, flush=True)
    print("TEST_COMPLETE")
