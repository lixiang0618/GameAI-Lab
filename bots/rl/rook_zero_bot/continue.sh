#!/bin/bash
# Run once from the project root after starting the four self-play workers.
set -euo pipefail
set -C
out=outputs/rook_zero/r1
for pid in "$@"; do
    while kill -0 "$pid" 2>/dev/null; do sleep 5; done
done
for seed in 115901 115902 115903 115904; do
    grep -q '^{' "$out/$seed.log" || { echo "Missing game $seed"; exit 1; }
done
nice -n 10 .venv/bin/python -m unittest bots.rl.rook_zero_bot.test_search
nvidia-smi
ps -C python,python3 -o pid,etime,comm || true
if pgrep -x 'python|python3' > /dev/null; then echo 'Other Python workers, pause'; exit 2; fi
if ! nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits | awk -F, '$1+0>0 || $2+0>0 {busy=1} END {exit busy || NR!=1}'; then
    echo 'GPU busy, pause'
    exit 2
fi
nice -n 10 .venv/bin/python -u -m bots.rl.rook_zero_bot.fit >"$out/fit.log" 2>&1
cat "$out/fit.log"
bash bots/rl/rook_zero_bot/eval.sh
echo PILOT_COMPLETE
