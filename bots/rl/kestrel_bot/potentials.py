"""Bounded antisymmetric potentials for the 15x15 two-player experiment."""
import math

NAMES = ("military", "economy", "production", "hq_safety")
WEIGHTS = (.40, .20, .10, .30)


def relative(a, b, reserve=0.):
    """One shared denominator per feature. Reserve has the same units as a,b."""
    denom = a + b + reserve
    return (a - b) / denom if denom else 0.


def features(g, seat):
    """Return own-minus-enemy features. Call only on nonterminal positions."""
    income, factories, army = [0]*3, [0]*3, [0.]*3
    danger = [0.]*3
    hq = {}
    for y in range(15):
        for x in range(15):
            t = g.grid.get_tile(x, y)
            if t.player not in (1, 2) or t.type not in ("h", "b", "t"):
                continue
            p = t.player
            income[p] += {"h":150, "b":100, "t":50}[t.type]
            factories[p] += int(t.type == "b")
            if t.type == "h":
                hq[p] = (x, y)
                danger[p] = 1. - t.health / t.max_health
    pressure = [0.]*3
    for u in g.units:
        p = u.player
        value = g.unit_data[u.type]["cost"] * u.health / u.max_health
        army[p] += value
        x, y = hq[3-p]
        distance = abs(u.x-x) + abs(u.y-y)
        pressure[3-p] += value * max(0., 1.-distance/4.)
    # Cap idle cash at three turns of maximal spending per factory.
    max_cost = max(v["cost"] for v in g.unit_data.values())
    def economy(p):
        return min(g.player_gold[p], 3*max_cost*factories[p]) + 3*income[p]
    def risk(p):
        return .7*danger[p] + .3*math.tanh(pressure[p]/400.)
    a, b = seat, 3-seat
    return (relative(army[a], army[b], 400.),
            relative(economy(a), economy(b), 400.),
            relative(factories[a], factories[b]),
            risk(b)-risk(a))


def manual(x):
    return sum(w*v for w,v in zip(WEIGHTS,x))


class Shaper:
    """Frozen instruments. Never send gradients into the evaluator."""
    def __init__(self,mode,weights=None):
        self.mode=self.identity=mode
        if mode=="learned_v1":
            import hashlib
            import torch
            from arena import REV
            from .potential_fit import OutcomeNet
            self.identity+=":"+hashlib.sha256(weights.read_bytes()).hexdigest()
            ck=torch.load(weights,map_location="cpu",weights_only=True)
            if ck["rev"]!=REV or tuple(ck["names"])!=NAMES:
                raise ValueError("Incompatible potential checkpoint")
            # Initializing the auxiliary MLP must not perturb policy samples.
            with torch.random.fork_rng(devices=[]):
                self.net=OutcomeNet().eval().requires_grad_(False)
            self.net.load_state_dict(ck["model"])
            # V1: production difference was zero in every labeled frame.
            # Its initial random column therefore carries no learned signal.
            self.net[0].weight[:,NAMES.index("production")].zero_()
        elif mode not in ("manual_v1","control_v1","hq_v1","tempo_v1"):
            raise ValueError(mode)

    def __call__(self,g,seat):
        if self.mode in ("control_v1","tempo_v1"):
            return 0.
        x=features(g,seat)
        if self.mode=="hq_v1":
            return .35*x[NAMES.index("hq_safety")]
        if self.mode=="manual_v1":
            return .2*manual(x)
        import torch
        return .2*self.net(torch.tensor(x,dtype=torch.float32)).item()
