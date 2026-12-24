"""Audit nested stops. A missing round boundary in a censored game is unknown."""
from collections import Counter
from itertools import product
import json
from pathlib import Path
import sys

first = 73501 if "73501" in sys.argv else 73401
reference = {73401: "control_v1/step3241984.pt", 73501: "control_v1/step1815552.pt"}[first]
root = Path(f"outputs/kestrel/ccnu/test{first}")
partial = "--partial" in sys.argv
if not partial:
    assert "TEST_COMPLETE" in root.with_suffix(".log").read_text()
    assert len(list(root.glob("*.json"))) == 144
for model in ("mixk","ordinary","warning"):
    counts = Counter()
    for seed, board, seat in product(range(73401,73409), ("valley","forward","open"), (1,2)):
        file = root/f"{seed}-{board}-{seat}-{model}.json"
        if partial and not file.exists():
            continue
        g = json.loads(file.read_text())
        assert (g["seed"],g["board"],g["seat"],g["model"]) == (seed,board,seat,model)
        assert g["reference"] == reference
        assert g["path"] == ("mixk70001/batch2048/step3569664.pt" if model=="mixk"
                            else f"warn73101_{model}/step3610624.pt")
        frames = g["frames"]
        end = frames["end"]
        result = end["result"]
        assert max(end["moves"]) <= 16384
        assert (result=="open") == ("16384" in frames)
        for key in ("4096","8192","16384","own4096","own8192","own16384","round200"):
            frame = frames.get(key)
            if frame is None:
                counts[key, "unknown" if result=="open" else result] += 1
                continue
            assert frame["result"] == "open"
            if key == "round200":
                assert frame["rounds"] == 200
            elif key.startswith("own"):
                assert frame["moves"][seat-1] == int(key[3:])
            else:
                assert max(frame["moves"]) == int(key)
            counts[key, "open"] += 1
            if key in ("8192","own8192","own16384","round200"):
                counts[key, "later", result] += 1
                if frame["hp"][0]>frame["hp"][1] and frame["units"][0]>frame["units"][1]:
                    counts[key, "ahead", result] += 1
    print(model, counts)
