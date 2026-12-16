#!/bin/zsh
# Battery check added to guard: kill when on battery and below 20%

# Memory watchdog: log free ratio and swap every 5 s; kill the target PID when a threshold is crossed.
# Usage: guard.sh <PID>   Thresholds: free below 15% three times in a row, or swap grown by more than 1536MB since start
PID=$1; LOW=0; SWAP0=$(sysctl -n vm.swapusage | awk '{for(i=1;i<=NF;i++) if($i=="used") {v=$(i+2); sub("M","",v); print int(v)}}'); LOG=logs/guard.log
echo "[$(date +%T)] guard start pid=$PID swap0=${SWAP0}MB" >> $LOG
while kill -0 $PID 2>/dev/null; do
  FREE=$(memory_pressure -Q 2>/dev/null | awk -F': ' '/free percentage/{gsub("%","",$2);print $2}')
  SWAP=$(sysctl -n vm.swapusage | awk '{for(i=1;i<=NF;i++) if($i=="used") {v=$(i+2); sub("M","",v); print v}}')
  echo "[$(date +%T)] free=${FREE}% swap_used=${SWAP}MB" >> $LOG
  if [ -n "$FREE" ] && [ "$FREE" -lt 15 ]; then LOW=$((LOW+1)); else LOW=0; fi
  BATT=$(pmset -g batt | grep -o '[0-9]*%' | head -1 | tr -d '%'); ONB=$(pmset -g batt | grep -c "Battery Power")
  if [ "$ONB" -gt 0 ] && [ -n "$BATT" ] && [ "$BATT" -lt 20 ]; then echo "[$(date +%T)] battery ${BATT}% on battery" >> $LOG; LOW=3; fi
  if [ "$LOW" -ge 3 ] || [ $(( ${SWAP%.*} - SWAP0 )) -gt 1536 ]; then
    echo "[$(date +%T)] KILL pid=$PID (free=${FREE}% swap=${SWAP}MB)" >> $LOG
    pkill -TERM -P $PID; kill -TERM $PID; sleep 5; kill -KILL $PID 2>/dev/null
    exit 1
  fi
  sleep 5
done
echo "[$(date +%T)] guard end pid=$PID" >> $LOG
