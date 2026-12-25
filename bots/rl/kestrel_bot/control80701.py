"""Complete the missing 8192 training controls for the paired valley trials."""
from itertools import product
from .mixk75901 import torch, hashlib, json, OUT, load, ordered
from .evaluate import match
from .cap79101_review import audit


def main():
    torch.set_num_threads(1)
    models = {}
    pins = audit(OUT)
    for trial in (78301, 78601):
        path = f"credit{trial}/span512/step3569664.pt"
        assert hashlib.sha256((OUT/path).read_bytes()).hexdigest() == pins[path]
        models[trial], steps = load(path)
        assert steps == 3569664
    root = OUT / "test80701"
    root.mkdir(exist_ok=False)

    def job(first, offset, seat):
        trial = {80501: 78301, 80601: 78601}[first]
        seed = first + offset
        game = match(models[trial], "K", seed, seat, 16384, "valley")
        return f"{seed}-valley-{seat}.json", dict(trial=trial, game=game)

    for name, data in ordered(job, product((80501, 80601), range(32), (1, 2)), 80701):
        with (root/name).open("x") as f:
            json.dump(data, f, allow_nan=False)
        print(name, data["game"]["result"], flush=True)
    print("TEST_COMPLETE")


if __name__ == "__main__":
    main()
