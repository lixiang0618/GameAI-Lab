"""Replay unmodified policy from three pre-incursion landmarks."""
from itertools import product
from .paired81601 import Paired, OUT, torch, json, load, match, SOURCE, PIN, audit, hashlib, ordered


def main():
    torch.set_num_threads(1)
    pins = {(SOURCE/"step3323904.pt").relative_to(OUT).as_posix():PIN, **audit(OUT)}
    cases = {}
    for file in sorted((OUT/"test81501").glob("*.json")):
        info = json.loads((OUT/"test81401"/file.name).read_text())
        path = info["path"]
        assert hashlib.sha256((OUT/path).read_bytes()).hexdigest() == pins[path]
        cases[int(info["source"][:5])] = load(path)[0],info["turn"]
    assert set(cases)=={81001,81002,81228}
    root = OUT/"test81701"
    root.mkdir(exist_ok=False)

    def job(draw, seed):
        net,turn = cases[seed]
        runs = {}
        for gap in (1,3,5):
            policy = Paired(net,turn-gap,-1,draw)
            g = match(policy,"K",seed,1,16384,"forward")
            assert policy.signature and not policy.steps
            runs[gap] = dict(signature=policy.signature,turn=turn-gap,
                             **{k:g[k] for k in ("result","reason","round","decisions")})
        return f"{seed}-{draw}.json",runs

    for name,runs in ordered(job,product(range(81601,81633),cases),81701):
        with (root/name).open("x") as f:
            json.dump(runs,f,allow_nan=False)
        print(name,*(r["result"] for r in runs.values()),flush=True)
    print("TEST_COMPLETE")


if __name__=="__main__":
    main()
