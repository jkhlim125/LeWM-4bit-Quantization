#!/bin/zsh
# Usage: scripts/run_extra.sh <name> <script path> [args...]  Runs any script under the same rules as run_measure.sh (one at a time, MPS cap, guard, caffeinate) (2026-11-28)
set -u
cd "$(dirname "$0")/.."
NAME=$1; SCRIPT=$2; shift 2
if pgrep -f "src/eval_q.py|src/measure.py|src/train_speed.py|src/realign.py|src/val_check.py|src/rank_check.py|src/probe.py|src/enc_cal.py|src/path_fidelity.py|src/full_cal.py|src/zp_fidelity" >/dev/null; then echo "Another run is active. One run at a time"; exit 2; fi
source .venv/bin/activate
export STABLEWM_HOME=$PWD/data PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.6 PYTORCH_MPS_LOW_WATERMARK_RATIO=0.5 PYTORCH_ENABLE_MPS_FALLBACK=1
mkdir -p results/m_$NAME logs
echo "[$(date '+%F %T')] start extra $NAME $SCRIPT $*" | tee -a logs/runs.log
caffeinate -i /usr/bin/time -l python -I $SCRIPT "$@" > results/m_$NAME/stdout.log 2> results/m_$NAME/stderr.log &
PID=$!; scripts/guard.sh $PID & GPID=$!
wait $PID; RC=$?; kill $GPID 2>/dev/null
PEAK=$(grep "peak memory footprint" results/m_$NAME/stderr.log | awk '{print $1}')
REAL=$(grep " real " results/m_$NAME/stderr.log | awk '{print $1}')
echo "[$(date '+%F %T')] end extra $NAME rc=$RC real=${REAL}s peak=${PEAK}B" | tee -a logs/runs.log
exit $RC
