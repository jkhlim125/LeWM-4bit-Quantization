"""Serial, resource-guarded recording queue. Never modifies historical results."""
from __future__ import annotations

import argparse
import fcntl
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n')


def resources():
    p = subprocess.run(['memory_pressure', '-Q'], capture_output=True, text=True)
    m = re.search(r'free percentage:\s*(\d+)%', p.stdout)
    q = subprocess.run(['sysctl', '-n', 'vm.swapusage'], capture_output=True, text=True)
    swap = re.search(r'used\s*=\s*([\d.]+)M', q.stdout)
    battery = subprocess.run(['pmset', '-g', 'batt'], capture_output=True, text=True).stdout
    bm = re.search(r'(\d+)%', battery)
    return dict(free_percent=int(m[1]) if m else None,
                swap_mb=float(swap[1]) if swap else None,
                battery_percent=int(bm[1]) if bm else None,
                on_battery='Battery Power' in battery,
                disk_free_bytes=shutil.disk_usage(ROOT).free)


def compare_trace(a, b):
    import numpy as np
    aa = [json.loads(s) for s in (a / 'trace.jsonl').read_text().splitlines()]
    bb = [json.loads(s) for s in (b / 'trace.jsonl').read_text().splitlines()]
    failures = []
    if len(aa) != len(bb):
        failures.append('trace length differs')
    for i, (x, y) in enumerate(zip(aa, bb)):
        for key in ('evaluation_index', 'environment_step', 'event', 'action',
                    'pixels_sha256', 'goal_sha256', 'reward', 'terminated', 'truncated'):
            if x.get(key) != y.get(key):
                failures.append(f'row {i}: {key}')
        za, zb = np.load(a / x['state_path']), np.load(b / y['state_path'])
        if set(za.files) != set(zb.files):
            failures.append(f'row {i}: state keys')
        else:
            # Wrapper-generated identity and wall-clock timing are not physics.
            for key in set(za.files) - {'id', 'render_time'}:
                if not np.array_equal(za[key], zb[key], equal_nan=True):
                    failures.append(f'row {i}: state {key}')
        za.close(); zb.close()
    ma = json.loads((a / 'metrics.json').read_text())
    mb = json.loads((b / 'metrics.json').read_text())
    if ma != mb:
        failures.append('evaluation metrics differ')
    return dict(passed=not failures, rows_off=len(aa), rows_on=len(bb),
                differences=failures[:30], comparison='exact actions, states, image hashes and metrics; wall times excluded')


def main():
    ap = argparse.ArgumentParser(__doc__)
    ap.add_argument('--phase', choices=['smoke', 'repeat', 'capture', 'reacher_smoke', 'reacher'], required=True)
    ap.add_argument('--workspace', type=Path, required=True)
    ap.add_argument('--bundle', type=Path, default=ROOT / 'reproduction/20261216-video-prep/bundle.json')
    ap.add_argument('--dry-run', action='store_true')
    ap.add_argument('--reset-seed', type=int, default=None)
    ap.add_argument('--dataset-manifest', type=Path)
    args = ap.parse_args()
    work = args.workspace.expanduser().resolve()
    if not work.is_relative_to(ROOT / 'reproduction'):
        raise ValueError('workspace must be inside project reproduction/')
    work.mkdir(parents=True, exist_ok=True)
    lock = (work / '.queue.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    bundle = json.loads(args.bundle.read_text())
    conditions = {c['id']: c for c in bundle['conditions']}
    for folder in ['runs', 'logs', 'hydra']:
        (work / folder).mkdir(exist_ok=True)
    smoke = [(f'smoke_{label}_{mode}', cid, [0], mode == 'on')
             for label, cid in [('fp', 'pusht_fp'), ('negzero', 'pusht_predictor_negzero')]
             for mode in ['off', 'on']]
    captures = [('precision_' + cid, cid, [0, 16, 33], True)
                for cid in ['pusht_fp', 'pusht_all_minmax', 'pusht_all_p999']]
    captures += [('intervention_' + cid, cid, [0, 12, 25, 37], True)
                 for cid in ['pusht_predictor_fixed', 'pusht_predictor_negzero',
                             'pusht_collapsed', 'pusht_collapsed_negfp']]
    captures += [('countercase_' + cid, cid, [0, 16, 33], True)
                 for cid in ['tworoom_fixedclip', 'tworoom_fixedclip_negzero']]
    if args.phase in ('capture', 'reacher'):
        parity = work / 'parity.json'
        if not parity.exists() or not json.loads(parity.read_text())['passed']:
            raise RuntimeError('capture requires passed real-model on/off smoke')
    queue = smoke if args.phase == 'smoke' else captures
    if args.phase in ('reacher', 'reacher_smoke'):
        if not args.dataset_manifest:
            raise ValueError('Reacher needs validated --dataset-manifest')
        queue = [('reacher_' + cid, cid, [0,16,33], True)
                 for cid in ['reacher_fp','reacher_encoder','reacher_ecal']]
        if args.phase == 'reacher_smoke':
            queue = [('smoke_reacher_' + mode, 'reacher_fp', [0], mode == 'on')
                     for mode in ['off','on']]
        else:
            check = work / 'reacher_parity.json'
            if not check.exists() or not json.loads(check.read_text())['passed']:
                raise RuntimeError('Reacher needs passed environment-specific on/off smoke')
    if args.phase == 'repeat':
        queue = [('smoke_fp_repeat_off', 'pusht_fp', [0], False)]
    env = os.environ.copy()
    env.update(STABLEWM_HOME=str(ROOT / 'data'), PYTORCH_MPS_HIGH_WATERMARK_RATIO='0.6',
               PYTORCH_MPS_LOW_WATERMARK_RATIO='0.5', PYTORCH_ENABLE_MPS_FALLBACK='1',
               HYDRA_FULL_ERROR='1', PYTHONUNBUFFERED='1')
    env.pop('RESULTS_JSONL', None)
    commands = []
    for name, cid, indices, enabled in queue:
        source = next(r for r in conditions[cid]['runs'] if r['seed'] == 42)
        config = ROOT / source['archived_config']['path']
        cmd = [sys.executable, str(ROOT / 'src/eval_q.py'),
               '--config-path=' + str(config.parent), '--config-name=config',
               'name=' + name, '+showcase_dir=' + str(work / 'runs' / name),
               '+showcase_indices=' + json.dumps(indices, separators=(',', ':')),
               '+save_video=' + str(enabled).lower(),
               'hydra.run.dir=' + str(work / 'hydra' / name)]
        # The historical seed-42 baseline CREATED this file. Capture only READS it.
        if cid == 'pusht_predictor_fixed':
            cmd += ['~quant.ranges_out', '+quant.ranges_in=' + str(ROOT / 'results/ranges/pred_w4a4_pusht.pt')]
        if cid == 'reacher_encoder':
            cmd += ['~quant.ranges_out', '+quant.ranges_in=' + str(ROOT / 'results/ranges/enc_w4a4_reacher.pt')]
        if cid.startswith('reacher_'):
            cmd.append('+showcase_dataset_manifest=' + str(args.dataset_manifest.resolve()))
        if args.reset_seed is not None:
            cmd.append('+showcase_reset_seed=' + str(args.reset_seed))
        commands.append(dict(name=name, condition=cid, indices=indices, save_video=enabled,
                             historical_run=source['name'], command=cmd))
    write_json(work / f'{args.phase}_queue.json', commands)
    if args.dry_run:
        print(json.dumps(dict(phase=args.phase, commands=len(commands),
                              episodes=sum(len(q['indices']) for q in commands)), indent=2))
        return
    deadline = time.monotonic() + 4 * 3600
    initial = resources()
    if initial['free_percent'] is None or initial['free_percent'] < 25:
        raise RuntimeError(f'insufficient/unreadable preflight memory: {initial}')
    if initial['disk_free_bytes'] < 8 * 1024**3:
        raise RuntimeError('less than 8 GiB disk headroom')
    history = []
    if (work / 'completed.json').exists():
        history = json.loads((work / 'completed.json').read_text())
    if sum(len(x['indices']) for x in history) + sum(len(x['indices']) for x in commands) > 49:
        raise RuntimeError('49 episode budget in this workspace exceeded (plus 5 archived diagnostic episodes)')
    for q in commands:
        out = work / 'runs' / q['name']
        if out.exists():
            raise FileExistsError(f'will not overwrite previous run: {out}')
        status = dict(phase=args.phase, status='running', current=q['name'],
                      started=time.strftime('%Y-%m-%d %H:%M:%S'), resources=resources())
        write_json(work / 'status.json', status)
        print('START', q['name'], flush=True)
        baseline = resources()
        low = 0
        with (work / 'logs' / (q['name'] + '.stdout.log')).open('x') as stdout, \
             (work / 'logs' / (q['name'] + '.stderr.log')).open('x') as stderr, \
             (work / 'logs' / (q['name'] + '.resources.jsonl')).open('x') as guard:
            proc = subprocess.Popen(['/usr/bin/caffeinate', '-i', '/usr/bin/time', '-l'] + q['command'], cwd=ROOT,
                                    env=env, stdout=stdout, stderr=stderr, start_new_session=True)
            reason = None
            while proc.poll() is None:
                state = resources()
                guard.write(json.dumps(dict(time=time.time(), **state)) + '\n'); guard.flush()
                low = low + 1 if state['free_percent'] is not None and state['free_percent'] < 15 else 0
                if low >= 3:
                    reason = 'free memory below 15 percent three checks'
                if state['swap_mb'] is not None and baseline['swap_mb'] is not None and state['swap_mb'] - baseline['swap_mb'] > 1536:
                    reason = 'swap increased by more than 1536 MB'
                if state['on_battery'] and (state['battery_percent'] or 0) < 30:
                    reason = 'battery below 30 percent'
                if state['disk_free_bytes'] < 2 * 1024**3:
                    reason = 'disk headroom below 2 GiB'
                if time.monotonic() > deadline:
                    reason = 'four-hour cutoff'
                if reason:
                    import signal
                    os.killpg(proc.pid, signal.SIGTERM)
                    try:
                        proc.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        os.killpg(proc.pid, signal.SIGKILL); proc.wait()
                    break
                time.sleep(5)
        if reason or proc.returncode != 0:
            write_json(work / 'status.json', dict(status='stopped', current=q['name'],
                       reason=reason or f'process exit {proc.returncode}', time=time.strftime('%Y-%m-%d %H:%M:%S')))
            raise RuntimeError(f'{q["name"]}: {reason or proc.returncode}; inspect its stderr log')
        result = json.loads((out / 'result.json').read_text())
        history.append({**{k: v for k, v in q.items() if k != 'command'}, 'result': result})
        write_json(work / 'completed.json', history)
        print('DONE', q['name'], 'success', result['success_rate'], flush=True)
        peak = re.search(r'(\d+)\s+peak memory footprint',
                         (work / 'logs' / (q['name'] + '.stderr.log')).read_text())
        if peak and int(peak[1]) > 8 * 1024**3:
            write_json(work / 'status.json', dict(status='stopped', current=q['name'], reason='peak footprint exceeded 8 GiB'))
            raise RuntimeError('peak footprint exceeded 8 GiB; no further runs')
    if args.phase == 'reacher_smoke':
        parity = compare_trace(work / 'runs/smoke_reacher_off', work / 'runs/smoke_reacher_on')
        write_json(work / 'reacher_parity.json', parity)
        if not parity['passed']:
            write_json(work / 'status.json', dict(status='stopped', phase=args.phase, reason='Reacher on/off mismatch'))
            raise RuntimeError('Reacher on/off mismatch')
    if args.phase == 'smoke':
        pairs = {label: compare_trace(work / 'runs' / f'smoke_{label}_off',
                                     work / 'runs' / f'smoke_{label}_on')
                 for label in ['fp', 'negzero']}
        parity = dict(passed=all(x['passed'] for x in pairs.values()), pairs=pairs)
        write_json(work / 'parity.json', parity)
        if not parity['passed']:
            write_json(work / 'status.json', dict(status='stopped', phase=args.phase,
                       reason='on/off mismatch; inspect parity.json', time=time.strftime('%Y-%m-%d %H:%M:%S')))
            raise RuntimeError('on/off mismatch; no automatic capture or rerun')
    write_json(work / 'status.json', dict(status='complete', phase=args.phase,
               time=time.strftime('%Y-%m-%d %H:%M:%S'), episodes=sum(len(x['indices']) for x in history)))
    print('PHASE COMPLETE', args.phase, flush=True)


if __name__ == '__main__':
    main()
