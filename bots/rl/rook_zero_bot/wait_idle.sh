#!/bin/bash
# Bounded wait. Never run another learner if an earlier launch wrote fit.log.
set -euo pipefail
out=outputs/rook_zero/r1
exec 9>"$out/wait.lock"
flock -n 9 || exit 1
for attempt in {1..72}; do
    if [[ -e "$out/fit.log" || -e "$out/model.pt" ]]; then exit 0; fi
    if ! pgrep -x 'python|python3' >/dev/null &&
        nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits |
        grep -Eq '^0, *0$'; then
        exec bash bots/rl/rook_zero_bot/continue.sh
    fi
    echo "$(date -Is) waiting $attempt"
    sleep 300
done
echo WAIT_EXPIRED
