#!/bin/zsh
# Usage: scripts/run.sh <run name> [hydra override ...]
# e.g.: scripts/run.sh fp_smoke eval.num_eval=4
# Rules: one at a time, MPS cap 0.6, guard, /usr/bin/time -l, caffeinate
set -u
cd "$(dirname "$0")/.."
NAME=$1; shift
if pgrep -f "src/eval_q.py|src/measure.py|src/train_speed.py|src/realign.py|src/val_check.py|src/rank_check.py|src/probe.py|src/enc_cal.py|src/path_fidelity.py|src/full_cal.py" >/dev/null; then echo "Another run is active. One run at a time"; exit 2; fi
source .venv/bin/activate
export STABLEWM_HOME=$PWD/data PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.6 PYTORCH_MPS_LOW_WATERMARK_RATIO=0.5 PYTORCH_ENABLE_MPS_FALLBACK=1 HYDRA_FULL_ERROR=1
mkdir -p results/$NAME logs
echo "[$(date '+%F %T')] start $NAME $*" | tee -a logs/runs.log
# Names starting with pusht_ use the PushT config and weights; a policy= argument selects those weights instead
CFG=tworoom; POL=policy=lewm_tworoom
case "$NAME" in pusht_*) CFG=pusht; POL=policy=lewm_pusht;; reacher_*) CFG=reacher; POL=policy=lewm_reacher;; esac
for x in "$@"; do case "$x" in policy=*) POL="";; esac; done
caffeinate -i /usr/bin/time -l python src/eval_q.py --config-name=$CFG ${POL:+$POL} solver.device=mps \
  name=$NAME hydra.run.dir=results/$NAME/hydra "$@" > results/$NAME/stdout.log 2> results/$NAME/stderr.log &
PID=$!
scripts/guard.sh $PID &
GPID=$!
wait $PID; RC=$?
kill $GPID 2>/dev/null
PEAK=$(grep "peak memory footprint" results/$NAME/stderr.log | awk '{print $1}')
REAL=$(grep " real " results/$NAME/stderr.log | awk '{print $1}')
echo "[$(date '+%F %T')] end $NAME rc=$RC real=${REAL}s peak=${PEAK}B" | tee -a logs/runs.log
grep "\[result\]\|\[quant\]" results/$NAME/stdout.log
exit $RC
