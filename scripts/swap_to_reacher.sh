#!/bin/zsh
# After all PushT runs finish, delete the PushT data and download the Reacher data and weights (approved 2026-11-27).
# Reacher is a single reacher.h5 (98,905,882,624 bytes) inside reacher.tar.zst (23.75GB). Extract while downloading; no archive is kept.
set -u
setopt pipefail
cd "$(dirname "$0")/.."
say() { echo "[$(date '+%F %T')] swap: $*" | tee -a logs/runs.log; }
# 1. Do not delete if PushT lines remain in the queue
if grep -v '^[[:space:]]*#' queue.txt | grep -q 'pusht'; then say "PushT lines still in queue, abort"; exit 1; fi
# 2. Delete PushT data (keep weights, checkpoints and results)
P=data/datasets/pusht_expert_train.h5
if [ -f $P ]; then rm -f $P && say "deleted $P"; fi
# 3. Check free space: Reacher 92.1GiB + margin
FREE=$(df -g ~ | tail -1 | awk '{print $4}')
if [ "$FREE" -lt 100 ]; then say "free ${FREE}Gi < 100Gi, abort before download"; exit 1; fi
say "reacher download start, free ${FREE}Gi"
curl -sSL --fail "https://huggingface.co/datasets/quentinll/lewm-reacher/resolve/main/reacher.tar.zst" | zstd -dq | tar -x -C data/datasets -f -
RC=$?
SZ=$(stat -f %z data/datasets/reacher.h5 2>/dev/null)
if [ $RC -eq 0 ] && [ "$SZ" = "98905882624" ]; then ST=ok; else ST="FAILED rc=$RC size=$SZ"; fi
say "reacher download end $ST, folder $(du -sh . | awk '{print $1}'), free $(df -h ~ | tail -1 | awk '{print $4}')"
[ "$ST" = ok ] || exit 1
mkdir -p data/datasets/dmc && ln -sf ../reacher.h5 data/datasets/dmc/reacher_random.h5 && say "linked dmc/reacher_random.h5 -> reacher.h5"
# 4. Weights: rename keys to transformers 5.x names and save as a checkpoint (same procedure as PushT)
mkdir -p data/hf_reacher data/checkpoints/lewm_reacher
for f in config.json weights.pt README.md; do
  curl -sSL --fail -o data/hf_reacher/$f "https://huggingface.co/quentinll/lewm-reacher/resolve/main/$f" || { say "weights download failed: $f"; exit 1; }
done
source .venv/bin/activate
python src/fix_keys.py data/hf_reacher/weights.pt data/checkpoints/lewm_reacher/weights.pt && cp data/hf_reacher/config.json data/checkpoints/lewm_reacher/ && say "lewm_reacher weights ready"
