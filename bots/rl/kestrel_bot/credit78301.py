"""Sequential CUDA trials, with identical late batch size and differing GAE cuts."""
import json
from . import train
from .stream_trial import run


def check():
    values = [i/1024 for i in range(1024)]
    for terminal in (0,511,512,777,1023):
        ends = [i==terminal for i in range(1024)]
        rewards = [float(d) for d in ends]
        full = train.window_gae(rewards,values,ends,.4,.995,1024)
        split = train.window_gae(rewards,values,ends,.4,.995,512)
        assert full.equal(train.gae(rewards,values,ends,.4,1.,.995))
        assert full[512:].equal(split[512:])
        assert split[terminal].item()==1-values[terminal]
        if terminal==511:
            assert full.equal(split)
        else:
            assert abs(split[511].item()-(values[512]-values[511]))<1e-6
    print("GAE_PASS",flush=True)


def main(independent=False):
    name_root = "credit78601" if independent else "credit78301"
    check()
    base = train.OUT/"mixk70001/batch2048"
    prefix = None if independent else json.loads((base/"audit.json").read_text())
    first = None
    for span in (512,1024):
        run(4,extended=True,tether=True,rotate=True,longer=True,late_k=True,credit=span, independent_credit=independent)
        root = train.OUT/name_root/f"span{span}"
        hashes = json.loads((root/"audit.json").read_text())
        rows = [json.loads(x) for x in (root/"metrics.jsonl").read_text().splitlines()]
        assert len(rows)==len(hashes)==100 and rows[-1]["steps"]==3569664
        if independent:
            assert all(r["seed_offset"] == 200000 for r in rows)
            if prefix is None:
                prefix = hashes
                baseline = rows
            assert [r["digest"] for r in rows[:80]] == [r["digest"] for r in baseline[:80]]
        for r in rows[:80]:
            name = f"step{r['steps']}.pt"
            assert hashes[name]==prefix[name]
        if first is not None:
            assert first["lanes"] == rows[80]["lanes"]
            assert first["trajectory"]==rows[80]["trajectory"]
            assert first["digest"]!=rows[80]["digest"]
        first = rows[80]
        print("ARM_VERIFIED",span,flush=True)
    print("CREDIT_COMPLETE",flush=True)


if __name__=="__main__":
    main()
