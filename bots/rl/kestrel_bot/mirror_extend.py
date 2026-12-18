"""Reproduce native mirror prefixes before extending budget to 8192 decisions."""
from collections import Counter
import json
import hashlib
import struct
import torch
from .train import OUT
from .duel import load
from .evaluate import match
from .eval_pool import ordered


class Attrition:
    """Separate net losses on our moves from net unit changes between decisions."""
    def __init__(self, policy, seat, late=None):
        self.policy = policy
        self.late = late
        self.prefix = hashlib.sha256()
        self.seat = seat
        self.previous = None
        self.steps = 0
        self.stats = Counter()

    def act(self, game):
        trace = self.steps >= 4096
        if trace:
            before = sum(u.player != self.seat for u in game.units)
            if self.previous is not None:
                delta = before - self.previous
                self.stats["net_between"] += delta
                self.stats["growth_intervals"] += int(delta > 0)
            self.stats["enemy_at_most_two"] += int(before <= 2)
            self.stats["decisions"] += 1
        result = (self.late if trace and self.late is not None else self.policy).act(game)
        if not trace:
            for t in result[0]:
                self.prefix.update(t.numpy().tobytes())
            self.prefix.update(struct.pack("<I", result[1]))
        if trace:
            self.previous = sum(u.player != self.seat for u in game.units)
            self.stats["net_removed"] += before - self.previous
        self.steps += 1
        return result


def run(batch, arm="streams6492", first=60701, align=False):
    ck = f"{arm}/batch{batch}/step3364864.pt"
    net, _ = load(ck)
    root = (OUT/ck).parent/f"hq-3364864-{first}"
    files = sorted(root.glob("mirror-*.json"))
    if len(files) != 16:
        raise ValueError("Missing reports")
    label = "late" if align else "mirror"
    dest = OUT/f"{label}{first}"/(f"batch{batch}" if first==60701 else arm)
    from .reflect_eval import Reflected
    dest.mkdir(parents=True, exist_ok=True)

    def extend(path):
        g = json.loads(path.read_bytes())
        if g["checkpoint"] != ck or g["board"] != "mirror":
            raise ValueError(path)
        if g["result"] != "open":
            return None
        observer = Attrition(net,g["seat"],Reflected(net) if align else None)
        r = match(observer,g["opponent"],g["seed"],g["seat"],8192,"mirror")
        at = next(x for x in r["potential_samples"] if x["step"] == 4096)
        if (g["decisions"] != 4096 or any(at[k] != v for k,v in g["position"].items())
                or r["checkpoints"][:8] != g["checkpoints"]
                or r["movement"]["before4096"] != g["movement"]["before4096"]):
            raise ValueError(f"Diverged at {path}")
        r.update(attrition=dict(observer.stats),checkpoint=ck, board="mirror", prefix=g["position"],
                 prefix_sha=observer.prefix.hexdigest(), late_align=align)
        if align:
            control = json.loads((OUT/f"mirror{first}"/dest.name/path.name).read_bytes())
            r["prefix_check"] = "sha256" if "prefix_sha" in control else "summary"
            if (control["prefix"] != r["prefix"] or control["checkpoint"] != ck
                    or ("prefix_sha" in control and control["prefix_sha"] != r["prefix_sha"])):
                raise ValueError("Mismatched native observation/action prefix")
        return r

    counts = Counter()
    for path,r in zip(files,ordered(extend,[(f,) for f in files],first),strict=True):
        if r is not None:
            with (dest/path.name).open("x") as out:
                json.dump(r,out)
            counts[r["result"]] += 1
    print("EXTENDED",batch,counts,flush=True)


if __name__ == "__main__":
    torch.set_num_threads(1)
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--mixed-first",type=int)
    p.add_argument("--align",action="store_true")
    args = p.parse_args()
    first = args.mixed_first
    if first:
        for arm in ("streams6492","mixed6492"):
            run(2048,arm,first,args.align)
    else:
        for batch in (512,2048):
            run(batch)
