#!/bin/zsh
# Check whether the 4-episode Reacher test (reacher_fp_smoke) wrote a result line. If not, remove the remaining Reacher lines from the queue and
# move them to logs/reacher_deferred.txt (re-add after fixing the config). If it did, continue.
cd "$(dirname "$0")/.."
python3 - <<'PY'
import json, time
ok = any(json.loads(l).get('name') == 'reacher_fp_smoke' and json.loads(l).get('success_rate') is not None
         for l in open('results/results.jsonl'))
stamp = time.strftime('%Y-%m-%d %H:%M:%S')
if ok:
    open('logs/runs.log', 'a').write(f'[{stamp}] gate: reacher smoke ok, continue\n')
else:
    L = open('queue.txt').read().split('\n')
    keep = [x for x in L if x.startswith('#') or 'reacher' not in x]
    moved = [x for x in L if not x.startswith('#') and 'reacher' in x]
    open('logs/reacher_deferred.txt', 'a').write('\n'.join(moved) + '\n')
    open('queue.txt', 'w').write('\n'.join(keep))
    open('logs/runs.log', 'a').write(f'[{stamp}] gate: reacher smoke FAILED, moved {len(moved)} reacher lines to logs/reacher_deferred.txt\n')
PY
