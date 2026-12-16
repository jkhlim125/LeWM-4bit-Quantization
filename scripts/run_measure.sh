#!/bin/zsh
# Usage: scripts/run_measure.sh <name> [measure.py args...]  Same rules as run.sh
set -u
cd "$(dirname "$0")/.."
NAME=$1; shift
SCRIPT=src/measure.py
if [ "$NAME" = "TRAIN" ]; then SCRIPT=src/train_speed.py; NAME=$1; elif [ "$NAME" = "REALIGN" ]; then SCRIPT=src/realign.py; NAME=$1; elif [ "$NAME" = "VALCHECK" ]; then SCRIPT=src/val_check.py; NAME=$1; elif [ "$NAME" = "RANKCHECK" ]; then SCRIPT=src/rank_check.py; NAME=$1; elif [ "$NAME" = "PROBE" ]; then SCRIPT=src/probe.py; NAME=$1; elif [ "$NAME" = "ENCCAL" ]; then SCRIPT=src/enc_cal.py; NAME=$1; elif [ "$NAME" = "PATHFID" ]; then SCRIPT=src/path_fidelity.py; NAME=$1; elif [ "$NAME" = "FULLCAL" ]; then SCRIPT=src/full_cal.py; NAME=$1; else set -- $NAME "$@"; fi
if pgrep -f "src/eval_q.py|src/measure.py|src/train_speed.py|src/realign.py|src/val_check.py|src/rank_check.py|src/probe.py|src/enc_cal.py|src/path_fidelity.py|src/full_cal.py" >/dev/null; then echo "Another run is active. One run at a time"; exit 2; fi
source .venv/bin/activate
export STABLEWM_HOME=$PWD/data PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.6 PYTORCH_MPS_LOW_WATERMARK_RATIO=0.5 PYTORCH_ENABLE_MPS_FALLBACK=1
mkdir -p results/m_$NAME logs
echo "[$(date '+%F %T')] start measure $NAME $*" | tee -a logs/runs.log
caffeinate -i /usr/bin/time -l python $SCRIPT "$@" > results/m_$NAME/stdout.log 2> results/m_$NAME/stderr.log &
PID=$!; scripts/guard.sh $PID & GPID=$!
wait $PID; RC=$?; kill $GPID 2>/dev/null
PEAK=$(grep "peak memory footprint" results/m_$NAME/stderr.log | awk '{print $1}')
REAL=$(grep " real " results/m_$NAME/stderr.log | awk '{print $1}')
echo "[$(date '+%F %T')] end measure $NAME rc=$RC real=${REAL}s peak=${PEAK}B" | tee -a logs/runs.log
grep "\[measure\]\|order check\|\[realign\].*val\|\[realign\] done\|\[val_check\]\|\[rank_check\]\|\[probe\]\|\[enc_cal\]\|\[path_fidelity\]\|\[full_cal\]" results/m_$NAME/stdout.log
exit $RC
