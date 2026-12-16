"""Encode every recorded candidate without inference, outcome selection or interpolation."""
import hashlib,json,subprocess
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
WORK=ROOT/'reproduction/20261216-seeded-recordings'
OUT=WORK/'raw-videos'

def main():
    OUT.mkdir(exist_ok=False)
    entries=[]
    for run in sorted((WORK/'runs').iterdir()):
        if run.name.startswith('smoke_'):continue
        capture=json.loads((run/'capture.json').read_text())
        if not capture['completed'] or not capture['save_video']:raise ValueError(run)
        for episode in capture['episodes']:
            index=episode['evaluation_index'];hz=episode['control_hz']
            # TwoRoom exposes environment steps without a physical clock.
            display_hz=hz or 5.
            source=run/f'episode_{index:03d}'/'frames'
            output=OUT/f'{run.name}__episode_{index:03d}.mp4'
            cmd=['/opt/homebrew/bin/ffmpeg','-hide_banner','-loglevel','error','-n',
                 '-framerate',str(display_hz),'-i',str(source/'%05d.png'),'-an',
                 '-c:v','libx264','-preset','fast','-crf','18','-pix_fmt','yuv420p',str(output)]
            subprocess.run(cmd,check=True)
            entries.append(dict(run=run.name,evaluation_index=index,video=output.name,
                                sha256=hashlib.sha256(output.read_bytes()).hexdigest(),
                                source_hz=hz,display_frames_per_second=display_hz,
                                clock='environment_seconds' if hz else 'presentation_only_5_environment_steps_per_second',
                                playback_speed=1. if hz else None,frames=len(list(source.glob('*.png'))),
                                initial_frame='dataset-injected policy observation; later frames actual simulator observations'))
    (OUT/'manifest.json').write_text(json.dumps(dict(videos=entries,note='All preselected candidates; no success-based filtering. Initial observation held for one control interval in these source clips.'),ensure_ascii=False,indent=2)+'\n')
    print('RAW VIDEOS COMPLETE',len(entries),flush=True)

if __name__=='__main__':main()
