"""Paired policy resampling at three archived HQ incursions, offline only."""
from itertools import product
from .branch81501 import Branch, encode, OUT, torch, json, load, match, SOURCE, PIN, audit, hashlib
from .eval_pool import ordered


class Paired(Branch):
    def __init__(self, net, turn, index, draw):
        super().__init__(net, turn, index)
        self.draw = draw
        self.signature = None

    def act(self, game):
        if game.turn_number == self.turn and self.signature is None:
            state, _ = encode(game)
            self.signature = hashlib.sha256(b"".join(x.numpy().tobytes() for x in state)).hexdigest()
            torch.manual_seed(self.draw)
        if self.index < 0:
            return self.net.act(game)
        return super().act(game)


def main():
    torch.set_num_threads(1)
    pins = {(SOURCE/"step3323904.pt").relative_to(OUT).as_posix():PIN, **audit(OUT)}
    cases = {}
    for file in sorted((OUT/"test81501").glob("*.json")):
        info = json.loads((OUT/"test81401"/file.name).read_text())
        path = info["path"]
        assert hashlib.sha256((OUT/path).read_bytes()).hexdigest() == pins[path]
        cases[int(info["source"][:5])] = (load(path)[0],info["turn"],json.loads(file.read_text()))
    assert set(cases)=={81001,81002,81228}
    root = OUT/"test81601"
    root.mkdir(exist_ok=False)

    def job(draw, seed):
        net,turn,old = cases[seed]
        runs = []
        for i,ref in enumerate(old):
            policy = Paired(net,turn,i-1,draw)
            g = match(policy,"K",seed,1,16384,"forward")
            assert policy.signature and policy.steps == ref.get("forced",[])
            runs.append(dict(signature=policy.signature,steps=policy.steps,
                             **{k:g[k] for k in ("result","reason","round","decisions")}))
        assert len({r["signature"] for r in runs})==1
        return f"{seed}-{draw}.json",runs

    for name,runs in ordered(job,product(range(81601,81633),cases),81601):
        with (root/name).open("x") as f:
            json.dump(runs,f,allow_nan=False)
        print(name,*(r["result"] for r in runs),flush=True)
    print("TEST_COMPLETE")


if __name__=="__main__":
    main()
