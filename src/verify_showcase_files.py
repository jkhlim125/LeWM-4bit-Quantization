"""Decode delivered MP4s and verify duration/frame count against manifests."""
import argparse,hashlib,json,subprocess
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
WORK=ROOT/'reproduction/20261216-seeded-recordings'

def probe(path):
    p=subprocess.run(['/opt/homebrew/bin/ffprobe','-v','error','-count_frames','-select_streams','v:0','-show_entries','stream=codec_name,width,height,nb_read_frames,r_frame_rate:format=duration','-of','json',str(path)],capture_output=True,text=True,check=True)
    subprocess.run(['/opt/homebrew/bin/ffmpeg','-v','error','-i',str(path),'-f','null','-'],capture_output=True,check=True)
    return json.loads(p.stdout)

def main():
    ap=argparse.ArgumentParser(__doc__)
    ap.add_argument('--video-dir',default='videos')
    args=ap.parse_args()
    items=[]
    for folder,key in [(args.video_dir,'clips'),('raw-videos','videos')]:
        manifest=json.loads((WORK/folder/'manifest.json').read_text())
        for row in manifest[key]:
            path=WORK/folder/row['video'];metadata=probe(path)
            stream=metadata['streams'][0]
            expected=(row['motion_frames']+row['intro_frames']+row['outro_frames']) if key=='clips' else row['frames']
            assert int(stream['nb_read_frames'])==expected,(path,stream,expected)
            if key=='clips':
                assert [stream['width'],stream['height']]==row['dimensions']
                assert abs(float(metadata['format']['duration'])-row['duration_s'])<.08
            digest=hashlib.sha256(path.read_bytes()).hexdigest()
            assert digest==row.get('video_sha256',row.get('sha256'))
            items.append(dict(path=str(path.relative_to(WORK)),metadata=metadata,sha256=digest,decoded_without_errors=True))
    assert len(items)==45,len(items)
    (WORK/'verification.json').write_text(json.dumps(dict(passed=True,checked_videos=len(items),items=items),indent=2)+'\n')
    print('VERIFIED',len(items),'videos',flush=True)

if __name__=='__main__':main()
