#!/bin/bash
set -euo pipefail
set -C
out=outputs/rook_zero/r1
test -s "$out/model.pt"
grep -q '^COMPLETE' "$out/fit.log"
for first in 116001 116003; do
    pids=()
    for s in "$first" "$((first+1))"; do
        for seat in 1 2; do
            nice -n 10 .venv/bin/python -u -m bots.rl.rook_zero_bot.game "$s" "$seat" >"$out/eval${s}_${seat}.log" 2>&1 &
            pids+=("$!")
        done
    done
    for pid in "${pids[@]}"; do wait "$pid"; done
done
echo COMPLETE >"$out/eval.done"
