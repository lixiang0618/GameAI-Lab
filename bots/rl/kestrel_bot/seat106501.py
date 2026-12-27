"""Matched development games for the independent seat allocation trial."""
import argparse
from hashlib import sha256
from itertools import product
from .history104601 import play, s, torch, json, random, np, ordered

CONTROL = "credit78601/span512/step3569664.pt"
PIN = "9aeaca60c1eb34361928f4ca575d141779a2a6d20dabdddc9b9ec58944e0c97a"


@torch.no_grad()
def script(net, name, seed, seat):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    g, enemy = s.train.setup(seed, seat, name, s.train.VALLEY)
    s.train.respond(g, seat, enemy)
    steps, marks = 0, {}
    while not g.game_over and steps < 8192:
        if steps % 128 == 0:
            s.train.check()
        for key, due in (("4096", steps == 4096), ("round200", g.turn_number >= 200)):
            if due and key not in marks:
                marks[key] = dict(steps=steps, **s.train.position_stats(g, seat))
        net.act(g)
        s.train.respond(g, seat, enemy)
        steps += 1
    return dict(seed=seed, seat=seat, steps=steps, marks=marks,
                result=s.train.outcome(g, seat), position=s.train.position_stats(g, seat),
                reason=g.end_reason if g.game_over else "open")


def main(candidate_pin=None, repeat=False, hq=False):
    torch.set_num_threads(1)
    path = "seat106401/span512/step3569664.pt" if candidate_pin else CONTROL
    if hq:
        assert candidate_pin
        path = 'hq107701/span512/step3569664.pt'
    pin = sha256((s.train.OUT/path).read_bytes()).hexdigest()
    assert pin == (candidate_pin or PIN)
    net, step = s.load(path)
    assert step == 3569664
    old, step = s.load(s.ROOT+"step3241984.pt")
    assert step == 3241984
    first = 106601 if candidate_pin else 106501
    start = 106801 if repeat else 106501
    if repeat:
        first += 300
    if hq:
        assert hasattr(net,'hq')
        first = 107901 if repeat else 107801
    root = s.train.OUT/f"test{first}"
    root.mkdir(exist_ok=False)

    def job(name, seed, seat):
        game = play(net, old, seed, seat) if name == "old" else script(net, name, seed, seat)
        return f"{seed}-{name}-{seat}.json", dict(game=game, opponent=name, pin=pin)

    jobs = product(("K", "B", "old"), range(start, start+32), (1, 2))
    for name, row in ordered(job, jobs, first):
        with (root/name).open("x") as file:
            json.dump(row, file, allow_nan=False)
        print(name, row["game"]["result"], flush=True)
    print("TEST_COMPLETE")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidate-pin")
    parser.add_argument('--repeat', action='store_true')
    parser.add_argument('--hq', action='store_true')
    main(**vars(parser.parse_args()))
