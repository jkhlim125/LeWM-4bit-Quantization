#!/bin/zsh
# After all Reacher runs finish, delete the Reacher data and re-download the PushT data (approved 2026-11-27: planned steps proceed without further approval).
set -u
setopt pipefail
cd "$(dirname "$0")/.."
say() { echo "[$(date '+%F %T')] swap: $*" | tee -a logs/runs.log; }
if grep -v '^[[:space:]]*#' queue.txt | grep -q 'reacher'; then say "Reacher lines still in queue, abort"; exit 1; fi
if [ -f data/datasets/reacher.h5 ]; then rm -f data/datasets/reacher.h5 data/datasets/dmc/reacher_random.h5 && say "deleted reacher.h5"; fi
FREE=$(df -g ~ | tail -1 | awk '{print $4}')
if [ "$FREE" -lt 60 ]; then say "free ${FREE}Gi < 60Gi, abort before download"; exit 1; fi
OUT=data/datasets/pusht_expert_train.h5
say "pusht download start, free ${FREE}Gi"
curl -sSL --fail "https://huggingface.co/datasets/quentinll/lewm-pusht/resolve/main/pusht_expert_train.h5.zst" | zstd -dq -o $OUT.part
RC=$?
SZ=$(stat -f %z $OUT.part 2>/dev/null)
if [ $RC -eq 0 ] && [ "$SZ" = "46300921856" ]; then mv $OUT.part $OUT; ST=ok; else ST="FAILED rc=$RC size=$SZ"; fi
say "pusht download end $ST, folder $(du -sh . | awk '{print $1}'), free $(df -h ~ | tail -1 | awk '{print $4}')"
[ "$ST" = ok ]
