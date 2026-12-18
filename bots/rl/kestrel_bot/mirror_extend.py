"""Reproduce native mirror prefixes before extending budget to 8192 decisions."""
from collections import Counter
import json
import torch
from .train import OUT
from .duel import load
from .evaluate import match
from .eval_pool import ordered


def run(batch):
    ck = f"streams6492/batch{batch}/step3364864.pt"
    net, _ = load(ck)
    root = (OUT/ck).parent/"hq-3364864-60701"
    files = sorted(root.glob("mirror-*.json"))
    if len(files) != 16:
        raise ValueError("Missing reports")
    dest = OUT/"mirror60701"/f"batch{batch}"
    dest.mkdir(parents=True, exist_ok=True)

    def extend(path):
        g = json.loads(path.read_bytes())
        if g["checkpoint"] != ck or g["board"] != "mirror":
            raise ValueError(path)
        if g["result"] != "open":
            return None
        r = match(net,g["opponent"],g["seed"],g["seat"],8192,"mirror")
        at = next(x for x in r["potential_samples"] if x["step"] == 4096)
        if (g["decisions"] != 4096 or any(at[k] != v for k,v in g["position"].items())
                or r["checkpoints"][:8] != g["checkpoints"]
                or r["movement"]["before4096"] != g["movement"]["before4096"]):
            raise ValueError(f"Diverged at {path}")
        r.update(checkpoint=ck, board="mirror", prefix=g["position"])
        return r

    counts = Counter()
    for path,r in zip(files,ordered(extend,[(f,) for f in files],60701),strict=True):
        if r is not None:
            with (dest/path.name).open("x") as out:
                json.dump(r,out)
            counts[r["result"]] += 1
    print("EXTENDED",batch,counts,flush=True)


if __name__ == "__main__":
    torch.set_num_threads(1)
    for batch in (512,2048):
        run(batch)
