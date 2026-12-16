#!/bin/zsh
# If the median squared relative error of the PushT encoder W4A3 output is below 0.40, the realignment test cannot discriminate, so
# move the remaining a3 lines to logs/a3_deferred.txt (2026-11-28; threshold recorded in log.md beforehand)
cd "$(dirname "$0")/.."
python3 - <<'PY'
import json, ast, time
rel = None
for l in open('results/enc_cal.jsonl'):
    d = json.loads(l)
    if d.get('name') == 'ecal_a3_probe':
        v = d.get('val_before'); v = ast.literal_eval(v) if isinstance(v, str) else v
        rel = v.get('rel_med')
stamp = time.strftime('%Y-%m-%d %H:%M:%S')
if rel is not None and rel >= 0.40:
    open('logs/runs.log', 'a').write(f'[{stamp}] gate_a3: rel_med {rel:.4f} >= 0.40, continue\n')
else:
    L = open('queue.txt').read().split('\n')
    keep = [x for x in L if x.startswith('#') or 'a3' not in x]
    moved = [x for x in L if not x.startswith('#') and 'a3' in x]
    open('logs/a3_deferred.txt', 'a').write('\n'.join(moved) + '\n')
    open('queue.txt', 'w').write('\n'.join(keep))
    open('logs/runs.log', 'a').write(f'[{stamp}] gate_a3: rel_med {rel} < 0.40 or missing, moved {len(moved)} a3 lines to logs/a3_deferred.txt\n')
PY
