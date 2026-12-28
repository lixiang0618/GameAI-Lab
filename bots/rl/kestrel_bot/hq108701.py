"""Continue only unresolved contact prefixes, checking the original trace."""
from .hq107001_eval import prefix, s, torch, ordered, json

if __name__ == "__main__":
    torch.set_num_threads(1)
    models = {}
    for key in ("hq107701", "hq108101"):
        models[key], step = s.load(key + "/span512/step3569664.pt")
        assert step == 3569664
    root = s.train.OUT / "test108701"
    root.mkdir(exist_ok=False)
    jobs = []
    for path in sorted((s.train.OUT / "test108601").glob("*.json")):
        seed, seat, opponent = path.stem.split("-")
        for key, game in json.loads(path.read_text()).items():
            if game["reason"] == "cut" and any(t["enemy"] == 0 for t in game["turns"]):
                jobs.append((int(seed), int(seat), opponent, key, game["turns"]))
    assert len(jobs) == 76

    def job(seed, seat, opponent, key, turns):
        game = prefix(models[key], seed, seat, opponent, detail=True, extend=True)
        assert game["turns"] == turns
        return f"{seed}-{seat}-{opponent}-{key}.json", game

    for name, row in ordered(job, jobs, 108701):
        with (root / name).open("x") as f:
            json.dump(row, f, allow_nan=False)
        print(name, flush=True)
    print("TEST_COMPLETE")
