"""Direct head-to-head against the shared parent, with both training seeds."""
from itertools import product
from .mixk75901 import torch, hashlib, json, OUT, load, duel, ordered
from .threat_trial import PIN, SOURCE
from .cap79101_review import audit


def main(short=False):
    torch.set_num_threads(1)
    path = SOURCE/"step3323904.pt"
    assert hashlib.sha256(path.read_bytes()).hexdigest() == PIN
    parent = path.relative_to(OUT).as_posix()
    ref, steps = load(parent)
    assert steps == 3323904
    models = {}
    for key, pin in audit(OUT).items():
        if key.startswith("credit" if short else "cap79101/"):
            assert hashlib.sha256((OUT/key).read_bytes()).hexdigest() == pin
            models[key], steps = load(key)
            assert steps == 3569664
    assert len(models)==2
    root = OUT/("test79701" if short else "test79601")
    root.mkdir(exist_ok=False)

    def job(seed, board, seat):
        games = {k:duel(net,ref,seed,seat,16384,board) for k,net in models.items()}
        return f"{seed}-{board}-{seat}.json", dict(board=board, reference=parent, games=games)

    jobs = product(range(79601,79633), ("valley","forward","open"), (1,2))
    for name, data in ordered(job,jobs,79601):
        with (root/name).open("x") as f:
            json.dump(data, f, allow_nan=False)
        print(name, *(g["result"] for g in data["games"].values()), flush=True)
    print("TEST_COMPLETE")


if __name__=="__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--short", action="store_true")
    main(**vars(parser.parse_args()))
