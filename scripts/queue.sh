#!/bin/zsh
# Pop the top line of queue.txt and run it with run.sh, one at a time. Lines can be appended to queue.txt while it runs.
# Line format: <run name> [hydra override ...]   lines starting with '#' are skipped
cd "$(dirname "$0")/.."
while true; do
  while pgrep -f "src/eval_q.py|src/measure.py|src/train_speed.py|src/realign.py|src/val_check.py|src/rank_check.py|src/probe.py|src/enc_cal.py|src/path_fidelity.py|src/full_cal.py" >/dev/null; do sleep 10; done
  # Start the next run only on AC power or with battery at 30% or more (approved 2026-11-27). guard kills below 20%
  W=0
  while true; do
    B=$(pmset -g batt); PCT=$(echo "$B" | grep -o '[0-9]*%' | head -1 | tr -d '%')
    if echo "$B" | grep -q "AC Power" || [ "${PCT:-0}" -ge 30 ]; then break; fi
    [ $W -eq 0 ] && echo "[$(date '+%F %T')] waiting for AC power (battery ${PCT}%)" >> logs/runs.log; W=1; sleep 60
  done
  LINE=$(grep -v '^\s*#' queue.txt | grep -v '^\s*$' | head -1)
  [ -z "$LINE" ] && { echo "[$(date '+%F %T')] queue empty" >> logs/runs.log; break; }
  python3 - "$LINE" <<'PY'
import sys
line=sys.argv[1]; L=open('queue.txt').read().splitlines()
L.remove(line); open('queue.txt','w').write('\n'.join(L)+('\n' if L else ''))
PY
  case "$LINE" in shell*) eval "${LINE#shell }";; measure*) eval "scripts/run_measure.sh ${LINE#measure }";; realign*) eval "scripts/run_measure.sh REALIGN ${LINE#realign }";; *) eval "scripts/run.sh $LINE";; esac || echo "[$(date '+%F %T')] FAILED: $LINE" >> logs/runs.log
  echo "$LINE" >> logs/done.txt
done
