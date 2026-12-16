#!/bin/zsh
# Download PushT data and extract it on the fly (no archive is kept on disk, so the folder stays under the 60GB limit). No login needed.
cd "$(dirname "$0")/.."
OUT=data/datasets/pusht_expert_train.h5
URL="https://huggingface.co/datasets/quentinll/lewm-pusht/resolve/main/pusht_expert_train.h5.zst"
echo "[$(date '+%F %T')] pusht download start, df: $(df -h ~ | tail -1 | awk '{print $4}') free" | tee -a logs/runs.log
curl -sSL --fail "$URL" | zstd -dq -o $OUT.part
RC=$?
SZ=$(stat -f %z $OUT.part 2>/dev/null)
if [ $RC -eq 0 ] && [ "$SZ" = "46300921856" ]; then mv $OUT.part $OUT; ST=ok; else ST="FAILED rc=$RC size=$SZ"; fi
echo "[$(date '+%F %T')] pusht download end $ST, folder $(du -sh . | awk '{print $1}'), df: $(df -h ~ | tail -1 | awk '{print $4}') free" | tee -a logs/runs.log
