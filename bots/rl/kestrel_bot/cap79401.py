"""Frozen HQ safety replication against B including the shared parent."""
from itertools import product
from .mixk75901 import torch, hashlib, json, OUT, load, ordered
from .evaluate import match
from .cap79101_review import audit
from .threat_trial import PIN, SOURCE


def main():
    torch.set_num_threads(1)
    parent = (SOURCE/"step3323904.pt").relative_to(OUT).as_posix()
    pins = {parent: PIN, **audit(OUT)}
    models = {}
    for path, pin in pins.items():
        assert hashlib.sha256((OUT/path).read_bytes()).hexdigest() == pin
        models[path], steps = load(path)
        assert steps == (3323904 if path == parent else 3569664)
    assert len(models) == 5
    root = OUT/"test79401"
    root.mkdir(exist_ok=False)

    def job(seed, board, seat):
        games = {path: match(net,"B",seed,seat,16384,board) for path,net in models.items()}
        return f"{seed}-{board}-{seat}.json", dict(board=board, opponent="B", games=games)

    jobs = product(range(79401,79433), ("valley","forward","open"), (1,2))
    for name, data in ordered(job,jobs,79401):
        with (root/name).open("x") as f:
            json.dump(data,f,allow_nan=False)
        print(name, *(g["result"] for g in data["games"].values()), flush=True)
    print("TEST_COMPLETE")


if __name__=="__main__":
    main()
