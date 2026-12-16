#!/bin/bash
# Run one v2 reproduction evaluation on MPS.
#   usage: run_v2.sh <name> [eval2.py args...]
#   e.g.   run_v2.sh fp_n10 --env tworoom --seed 42 --n-steps 10
# Exit codes: 2 = another evaluation is running (not started, no waiting),
#             0 = done, or <name> already in results_v2.jsonl (FORCE=1 reruns),
#             other = eval2.py failure (see logs_v2/<name>.log).
# Queue: while read -r l; do [ -n "$l" ] && ./run_v2.sh $l || break; done < queue_v2.txt
set -u

V2="$(cd "$(dirname "$0")" && pwd)"
LEWM="${LEWM_ROOT:-$(cd "$V2/../lewm-quant" && pwd)}"
PY="$LEWM/.venv/bin/python"

NAME="${1:-}"
if [ -z "$NAME" ]; then
  echo "usage: run_v2.sh <name> [eval2.py args...]" >&2
  exit 64
fi
shift
case "$NAME" in
  *[!A-Za-z0-9_.-]*) echo "[run_v2] bad name: $NAME" >&2; exit 64 ;;
esac

# another evaluation (original eval_q.py, this eval2.py, upstream eval.py) running?
BUSY_PATTERN="${BUSY_PATTERN:-eval_q\.py|eval2\.py|eval_wm\.py|[ /]eval\.py}"
if busy="$(pgrep -fl -- "$BUSY_PATTERN")"; then
  echo "[run_v2] another evaluation is running; not starting $NAME" >&2
  echo "$busy" >&2
  exit 2
fi

OUT="$V2/results_v2.jsonl"
if [ -z "${FORCE:-}" ] && [ -f "$OUT" ] && grep -q "\"name\": \"$NAME\"," "$OUT"; then
  echo "[run_v2] $NAME already in results_v2.jsonl (FORCE=1 to rerun)"
  exit 0
fi

export STABLEWM_HOME="${STABLEWM_HOME:-$LEWM/data}"
export PYTORCH_ENABLE_MPS_FALLBACK=1
export PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.6
export PYTORCH_MPS_LOW_WATERMARK_RATIO=0.5

mkdir -p "$V2/logs_v2"
LOG="$V2/logs_v2/$NAME.log"
echo "[run_v2] $(date '+%F %T') start $NAME $*" | tee -a "$LOG"
caffeinate -i "$PY" -I "$V2/eval2.py" --name "$NAME" --device mps --out "$OUT" "$@" \
  </dev/null >>"$LOG" 2>&1
rc=$?
echo "[run_v2] $(date '+%F %T') end $NAME rc=$rc" | tee -a "$LOG"
grep -E '^\[eval2\] success_rate' "$LOG" | tail -1
exit $rc
