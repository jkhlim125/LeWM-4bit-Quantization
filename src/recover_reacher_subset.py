"""Stream immutable official archive into a sparse, explicitly partial HDF5.
Never use the sparse file without its row-checking dataset adapter.
"""
import argparse, fcntl, hashlib, json, os, shutil, subprocess, tarfile, time
from pathlib import Path
import h5py
import hdf5plugin  # noqa
from run_showcase import resources

ROOT=Path(__file__).resolve().parents[1]
URL='https://huggingface.co/datasets/quentinll/lewm-reacher/resolve/e70a080d0d04c6072123c9ebd343acf7fff28dbf/reacher.tar.zst'
SIZE=98905882624

def main():
    ap=argparse.ArgumentParser(__doc__)
    ap.add_argument('--workspace',type=Path,default=ROOT/'reproduction/20261216-reacher-recovery')
    ap.add_argument('--bundle',type=Path,default=ROOT/'reproduction/20261216-three-task-prep/bundle.json')
    ap.add_argument('--plan-only',action='store_true')
    args=ap.parse_args(); work=args.workspace.resolve()
    if not args.plan_only:
        lock=(ROOT/'reproduction/20261216-seeded-recordings/.queue.lock').open('a')
        print('Waiting for the serial model queue lock before recovery',flush=True)
        fcntl.flock(lock,fcntl.LOCK_EX)
    bundle=json.loads(args.bundle.read_text())
    condition=next(c for c in bundle['conditions'] if c['id']=='reacher_fp')
    pool=condition['runs'][0]['historical_evaluation_pool']['dataset_row_indices']
    rows=sorted({pool[i]+delta for i in [0,16,33] for delta in [0,25]})
    selected={r//100*100 for r in rows}
    intervals=[(0,16*1024**2)]
    with h5py.File(work/'metadata_probe.h5','r') as f:
        for key in f:
            ds=f[key]
            def collect(c):
                if key!='pixels' or c.chunk_offset[0] in selected:
                    intervals.append((c.byte_offset,c.byte_offset+c.size))
            ds.id.chunk_iter(collect)
    merged=[]
    for a,b in sorted(intervals):
        if merged and a<=merged[-1][1]: merged[-1][1]=max(b,merged[-1][1])
        else: merged.append([a,b])
    plan=dict(source=URL, logical_size=SIZE, selected_rows=rows, pixel_chunk_starts=sorted(selected),
              restored_intervals=merged, stored_bytes=sum(b-a for a,b in merged),
              note='Partial sparse file: only listed pixel chunks are valid. All nonpixel chunks and metadata restored.')
    (work/'recovery_plan.json').write_text(json.dumps(plan,indent=2)+'\n')
    print(json.dumps({k:v for k,v in plan.items() if k!='restored_intervals'}),flush=True)
    if args.plan_only:return
    target=work/'selected_reacher.h5'
    if target.exists():raise FileExistsError(target)
    start=time.monotonic(); index=0; offset=0; last=0; low=0
    baseline=resources()
    if baseline['free_percent'] is None or baseline['free_percent']<25:
        raise RuntimeError('memory preflight failed')
    err=(work/'stream.stderr.log').open('x')
    curl=subprocess.Popen(['curl','-fL','--retry','2',URL],stdout=subprocess.PIPE,stderr=err)
    zstd=subprocess.Popen(['/opt/homebrew/bin/zstd','-dq'],stdin=curl.stdout,stdout=subprocess.PIPE,stderr=err)
    curl.stdout.close()
    try:
        with target.open('xb') as out:
            out.truncate(SIZE)
            with tarfile.open(fileobj=zstd.stdout,mode='r|') as archive:
                member=next(m for m in archive if m.name.endswith('reacher.h5'))
                if member.size!=SIZE:raise ValueError(f'archive size {member.size}')
                source=archive.extractfile(member)
                while True:
                    block=source.read(4*1024**2)
                    if not block:break
                    end=offset+len(block)
                    while index<len(merged) and merged[index][1]<=offset:index+=1
                    j=index
                    while j<len(merged) and merged[j][0]<end:
                        a,b=merged[j]; lo=max(a,offset); hi=min(b,end)
                        if hi>lo:
                            out.seek(lo);out.write(block[lo-offset:hi-offset])
                        j+=1
                    offset=end
                    if time.monotonic()-last>30:
                        last=time.monotonic()
                        status=dict(status='streaming',uncompressed_bytes=offset,total_bytes=SIZE,
                                    elapsed_seconds=round(last-start),stored_bytes=target.stat().st_blocks*512)
                        (work/'recovery_status.json').write_text(json.dumps(status,indent=2)+'\n')
                        print(json.dumps(status),flush=True)
                        if shutil.disk_usage(work).free<2*1024**3:raise RuntimeError('disk guard')
                        if last-start>4*3600:raise RuntimeError('four-hour cutoff')
                        state=resources()
                        low=low+1 if (state['free_percent'] or 0)<15 else 0
                        if low>=3:raise RuntimeError('memory guard')
                        if state['swap_mb']-baseline['swap_mb']>1536:raise RuntimeError('swap guard')
                        if state['on_battery'] and state['battery_percent']<30:raise RuntimeError('battery guard')
                if offset!=SIZE:raise RuntimeError(f'truncated source {offset}')
        if zstd.wait()!=0 or curl.wait()!=0:raise RuntimeError('archive stream failed')
        hashes={}
        with h5py.File(target,'r') as f:
            for key in f:
                if key!='pixels':
                    a=f[key][:];hashes[key]=hashlib.sha256(a.tobytes()).hexdigest()
            for row in rows:
                image=f['pixels'][row]
                if image.shape!=(224,224,3) or image.std()==0:raise RuntimeError(f'invalid frame {row}')
                hashes[f'pixels_row_{row}']=hashlib.sha256(image.tobytes()).hexdigest()
        plan.update(status='complete',path=str(target),validated_sha256=hashes,
                    elapsed_seconds=time.monotonic()-start,physical_bytes=target.stat().st_blocks*512)
        (work/'dataset_manifest.json').write_text(json.dumps(plan,indent=2)+'\n')
        (work/'recovery_status.json').write_text(json.dumps({k:v for k,v in plan.items() if k not in ('restored_intervals','validated_sha256')},indent=2)+'\n')
        print('RECOVERY COMPLETE',flush=True)
    finally:
        for p in (zstd,curl):
            if p.poll() is None:p.terminate()
        err.close()

if __name__=='__main__':main()
