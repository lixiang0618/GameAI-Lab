"""Earlier gated Top-p on development games, reusing frozen controls."""
from itertools import product
import hashlib
import json
import torch
from .mixk73601 import PATH, PIN, NAMES
from .mixk74701 import Ahead
from .duel import load
from .eval_pool import ordered
from .evaluate import match
from .train import OUT


def run():
    torch.set_num_threads(1)
    assert hashlib.sha256((OUT/PATH).read_bytes()).hexdigest() == PIN
    net, _ = load(PATH)
    root = OUT/"test74801"
    root.mkdir(exist_ok=False)

    def job(name, seed, seat):
        file = f"{seed}-{name}-{seat}.json"
        base = json.loads((OUT/"test73801"/file).read_text())
        actor = Ahead(net, switch=1024)
        row = match(actor, name, seed, seat, 16384, "valley")
        for key in ("potential_samples", "checkpoints"):
            prefix = lambda g: [x for x in g[key] if x["step"] <= actor.switch]
            assert json.loads(json.dumps(prefix(row))) == prefix(base)
        assert (actor.snapshot is not None) == (base["decisions"]>actor.switch)
        if actor.snapshot:
            assert all(base["potential_samples"][8][k]==v for k,v in actor.snapshot.items())
        if not actor.active:
            assert all(row[k]==base[k] for k in ("decisions","result","position","taken"))
        return file, dict(row, switch=actor.switch, top_p=.9, active=actor.active,
                          snapshot=actor.snapshot)

    jobs = product(NAMES, range(73801,73817), (1,2))
    for file, row in ordered(job, jobs, 74801):
        with (root/file).open("x") as f:
            json.dump(row, f, allow_nan=False)
        print(file, row["result"], row["decisions"], row["active"], flush=True)
    print("TEST_COMPLETE")


if __name__ == "__main__":
    run()
