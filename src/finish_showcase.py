"""Continue approved serial recovery/capture/render stages; no model API calls."""
import fcntl, json, subprocess, sys, time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
WORK=ROOT/'reproduction/20261216-seeded-recordings'
BUNDLE=ROOT/'reproduction/20261216-three-task-prep/bundle.json'
MANIFEST=ROOT/'reproduction/20261216-reacher-recovery/dataset_manifest.json'

def state(status, **kwargs):
    (WORK/'pipeline_status.json').write_text(json.dumps(dict(status=status,time=time.strftime('%F %T'),**kwargs),indent=2)+'\n')

def main():
    lock=(WORK/'.pipeline.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    state('waiting_for_recovery')
    queue_lock=(WORK/'.queue.lock').open('a')
    fcntl.flock(queue_lock,fcntl.LOCK_EX)
    if not MANIFEST.exists() or json.loads(MANIFEST.read_text()).get('status')!='complete':
        raise RuntimeError('Recovery did not complete; no capture or zero-filled fallback')
    fcntl.flock(queue_lock,fcntl.LOCK_UN)
    for phase in ['reacher_smoke','reacher']:
        state('running',phase=phase)
        cmd=[sys.executable,'src/run_showcase.py','--phase',phase,'--workspace',str(WORK),
             '--bundle',str(BUNDLE),'--dataset-manifest',str(MANIFEST),'--reset-seed','42000']
        subprocess.run(cmd,cwd=ROOT,check=True)
    state('running',phase='render')
    subprocess.run([sys.executable,'src/render_showcase.py','--workspace',str(WORK),
                    '--bundle',str(BUNDLE),'--clips','task','precision','intervention','countercase','reacher'],cwd=ROOT,check=True)
    state('running',phase='encode_all_candidates')
    subprocess.run([sys.executable,'src/encode_raw_showcase.py'],cwd=ROOT,check=True)
    state('complete',phase='render')

if __name__=='__main__':
    try:main()
    except Exception as e:
        state('stopped',reason=str(e));raise
