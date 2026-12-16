"""Render recorded PNG/NPZ files offline. Never imports models or environments.

Example (after the recording queue finishes):
  .venv/bin/python src/render_showcase.py --workspace reproduction/20261216-recordings
The output directory must not exist. No overwrite or model execution is offered.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
FONT = Path('/System/Library/Fonts/AppleSDGothicNeo.ttc')
BG, CARD, INK, MUTED = '#eff0ed', '#ffffff', '#212b30', '#59646a'
ACCENT, SUCCESS, FAILURE = '#346d78', '#167354', '#a24839'


@dataclass(frozen=True)
class Panel:
    run: str
    condition: str
    title: str
    detail: str


@dataclass(frozen=True)
class Clip:
    name: str
    title: str
    description: str
    panels: tuple[Panel, ...]
    size: tuple[int, int] = (1280, 720)


FP = Panel('precision_pusht_fp', 'pusht_fp', 'FP', 'original precision')
CLIPS = {
    'reacher': Clip('05_reacher', 'Reacher: move the arm to the goal pose',
                    'Compare encoder quantization and calibration from the same start and goal.', (
        Panel('reacher_reacher_fp', 'reacher_fp', 'FP', 'original precision'),
        Panel('reacher_reacher_encoder', 'reacher_encoder', 'Encoder W4A4', 'original quantization range'),
        Panel('reacher_reacher_ecal', 'reacher_ecal', 'Calibrated Encoder W4A4', 'calibrated encoder checkpoint'),
    )),
    'task': Clip('01_task', 'PushT: push the block into the goal pose',
                 'Choose the next action from the current and goal observations.', (FP,)),
    'precision': Clip('02_precision', 'Changing precision from the same start',
                     'Whole-model W4A4 · also separates the range-setting method.', (
        FP,
        Panel('precision_pusht_all_minmax', 'pusht_all_minmax', 'W4A4 · min/max', 'whole-model quantization'),
        Panel('precision_pusht_all_p999', 'pusht_all_p999', 'W4A4 · p99.9', 'whole-model quantization'),
    )),
    'intervention': Clip('03_intervention', 'Erase negatives, then restore them',
                        'Top: reference range / bottom: collapsed range · the two rows use different ranges.', (
        Panel('intervention_pusht_predictor_fixed', 'pusht_predictor_fixed', 'Reference range', 'Predictor W4A4'),
        Panel('intervention_pusht_predictor_negzero', 'pusht_predictor_negzero', 'Reference range + negatives removed', 'only negative adaLN inputs set to 0'),
        Panel('intervention_pusht_collapsed', 'pusht_collapsed', 'Collapsed range', 'Predictor W4A4 · c4_7'),
        Panel('intervention_pusht_collapsed_negfp', 'pusht_collapsed_negfp', 'Collapsed range + negatives restored', 'only negative adaLN inputs kept FP'),
    ), (1280, 960)),
    'countercase': Clip('04_countercase', 'TwoRoom: a counterexample under the same negative removal',
                       'Predictor W4A4 · 30 CEM iterations · upper bound 7.12 · both conditions share start and goal.', (
        Panel('countercase_tworoom_fixedclip', 'tworoom_fixedclip', 'Reference range', 'fixed upper bound that keeps negatives'),
        Panel('countercase_tworoom_fixedclip_negzero', 'tworoom_fixedclip_negzero', 'Same range + negatives removed', 'only negative adaLN inputs set to 0'),
    )),
}


def read_json(path):
    return json.loads(Path(path).read_text())


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def pixel_sha(value):
    a = np.ascontiguousarray(value)
    return hashlib.sha256(str(a.dtype).encode() + str(a.shape).encode() + a.tobytes()).hexdigest()


def rgb_frame(value):
    a = np.asarray(value)
    while a.ndim > 3:
        a = a[-1]
    if a.ndim != 3 or a.shape[-1] != 3 or a.dtype != np.uint8:
        raise ValueError(f'expected uint8 HWC RGB frame, got {a.shape} {a.dtype}')
    return a


class Episode:
    def __init__(self, work, panel, index, historical_rate):
        self.work, self.panel, self.index = Path(work).resolve(), panel, index
        self.run = self.work / 'runs' / panel.run
        self.capture = read_json(self.run / 'capture.json')
        self.result = read_json(self.run / 'result.json')
        if not self.capture.get('completed') or not self.capture.get('save_video'):
            raise ValueError(f'{panel.run}: capture incomplete or raw recording disabled')
        selected = self.result['evaluation_indices']
        if index not in selected:
            raise ValueError(f'{panel.run}: evaluation index {index} was not recorded')
        self.success = bool(self.result['successes'][selected.index(index)])
        self.entry = next(e for e in self.capture['episodes'] if e['evaluation_index'] == index)
        self.final_step = int(self.entry['environment_steps'])
        self.hz = self.entry.get('control_hz')
        self.historical_rate = float(historical_rate)
        all_rows = [json.loads(line) for line in (self.run / 'trace.jsonl').read_text().splitlines()]
        self.rows = [row for row in all_rows if row['evaluation_index'] == index]
        if [r['environment_step'] for r in self.rows] != list(range(self.final_step + 1)):
            raise ValueError(f'{panel.run}: missing or repeated environment steps')
        self.frames = []
        self.raw_hashes = {}
        for row in self.rows:
            if not row.get('frame_path'):
                raise ValueError(f'{panel.run}: raw frame missing at step {row["environment_step"]}')
            path = (self.run / row['frame_path']).resolve()
            if not path.is_relative_to(self.run.resolve()):
                raise ValueError('frame path escapes its source run')
            with Image.open(path) as image:
                pixels = np.asarray(image.convert('RGB'))
            if pixel_sha(pixels) != row['pixels_sha256']:
                raise ValueError(f'{path}: pixel hash differs from trace')
            self.frames.append(path)
            self.raw_hashes[str(path.relative_to(self.work))] = sha256(path)
        episode_dir = self.run / f'episode_{index:03d}'
        with np.load(episode_dir / 'goal.npz', allow_pickle=False) as goal:
            goal_pixels = rgb_frame(goal['goal'])
        if pixel_sha(goal_pixels) != self.rows[0]['goal_sha256']:
            raise ValueError(f'{panel.run}: goal differs from trace')
        if any(r['goal_sha256'] != self.rows[0]['goal_sha256'] for r in self.rows):
            raise ValueError(f'{panel.run}: goal changes within episode')
        self.goal = Image.fromarray(goal_pixels)
        self.goal_hash = self.rows[0]['goal_sha256']
        self.initial_hash = self.rows[0]['pixels_sha256']
        physical = next((s for s in self.capture.get('initial_physical_snapshots', [])
                         if s['evaluation_index'] == index), None)
        if physical is None:
            raise ValueError(f'{panel.run}: actual initial physical snapshot is required')
        physical_path = self.run / physical['path']
        with np.load(physical_path, allow_pickle=False) as arrays:
            self.physical_hashes = {k: pixel_sha(arrays[k]) for k in arrays.files}
        if self.physical_hashes != physical['arrays_sha256']:
            raise ValueError(f'{panel.run}: initial physical snapshot hash differs from metadata')
        for path in [self.run / 'capture.json', self.run / 'result.json',
                     self.run / 'config.yaml', self.run / 'starts.json',
                     self.run / 'trace.jsonl', episode_dir / 'goal.npz',
                     episode_dir / 'initial.npz', episode_dir / 'final.npz',
                     episode_dir / 'actions.npz', physical_path]:
            self.raw_hashes[str(path.relative_to(self.work))] = sha256(path)

    def image(self, step):
        with Image.open(self.frames[min(step, self.final_step)]) as image:
            return image.convert('RGB').copy()

    def audit(self):
        return dict(run=self.panel.run, condition=self.panel.condition,
                    evaluation_index=self.index, start=self.entry, success=self.success,
                    historical_rate_percent=self.historical_rate,
                    initial_pixels_sha256=self.initial_hash, goal_pixels_sha256=self.goal_hash,
                    reset_control=self.capture.get('reset_control'),
                    initial_physical_arrays_sha256=self.physical_hashes,
                    raw_files_sha256=self.raw_hashes)


def validate_pairing(episodes):
    first = episodes[0]
    for ep in episodes[1:]:
        for key in ('row_index', 'episode_id', 'start_step', 'goal_step'):
            if ep.entry[key] != first.entry[key]:
                raise ValueError(f'{ep.panel.run}: mismatched {key}')
        if ep.initial_hash != first.initial_hash or ep.goal_hash != first.goal_hash:
            raise ValueError(f'{ep.panel.run}: initial/goal observation differs across conditions')
        if ep.physical_hashes != first.physical_hashes:
            raise ValueError(f'{ep.panel.run}: actual initial physical snapshot differs across conditions')
        if ep.hz != first.hz:
            raise ValueError('control_hz differs across panels; cannot synchronize')


def playback(episodes, fps, speed):
    """Each raw step is held, never interpolated. Unknown physics use display fps."""
    hz = episodes[0].hz
    source_hz = float(hz) if hz else float(fps)
    duration = (max(ep.final_step for ep in episodes) + 1) / (source_hz * speed)
    count = max(1, math.ceil(duration * fps))
    return source_hz, count


def candidate_outcomes(work, panels, chosen):
    candidates = []
    for panel in panels:
        run = Path(work) / 'runs' / panel.run
        result, capture = read_json(run / 'result.json'), read_json(run / 'capture.json')
        mapping = dict(zip(result['evaluation_indices'], result['successes']))
        for entry in capture['episodes']:
            index = entry['evaluation_index']
            candidates.append(dict(run=panel.run, condition=panel.condition,
                                   **entry, success=bool(mapping[index]),
                                   selected=index == chosen,
                                   selection_reason='explicit index set before rendering' if index == chosen
                                   else 'recorded candidate retained; not selected for this clip'))
    return candidates


class Composer:
    def __init__(self, clip, episodes, font_path, speed, fps):
        self.clip, self.episodes = clip, episodes
        self.font_path, self.speed, self.fps = str(font_path), speed, fps
        self.fonts = {}

    def font(self, size):
        if size not in self.fonts:
            self.fonts[size] = ImageFont.truetype(self.font_path, size)
        return self.fonts[size]

    def text(self, draw, xy, text, size=20, fill=INK, max_width=None):
        font = self.font(size)
        while max_width and draw.textbbox((0, 0), text, font=font)[2] > max_width and size > 12:
            size -= 1
            font = self.font(size)
        draw.text(xy, text, font=font, fill=fill)

    def paste(self, canvas, image, box):
        x, y, size = box
        canvas.paste(image.resize((size, size), Image.Resampling.LANCZOS), (x, y))

    def status(self, draw, ep, step, xy, final=False, size=19):
        if step >= ep.final_step or final:
            label = f'Done · this case {"success" if ep.success else "failure"}'
            self.text(draw, xy, label, size, SUCCESS if ep.success else FAILURE)
        else:
            self.text(draw, xy, 'Running', size, ACCENT)

    def panel(self, canvas, draw, ep, step, box, compact=False):
        x, y, w, h = box
        draw.rounded_rectangle((x, y, x + w, y + h), radius=14, fill=CARD)
        self.text(draw, (x + 18, y + 10), ep.panel.title, 23, max_width=w - 36)
        self.text(draw, (x + 18, y + 42), ep.panel.detail, 17, MUTED)
        if compact:
            self.text(draw, (x + 18, y + 69), 'Current observation', 14, MUTED)
            self.paste(canvas, ep.image(step), (x + 18, y + 91, 216))
            side = x + 256
            self.text(draw, (side, y + 69), 'Goal observation', 14, MUTED)
            self.paste(canvas, ep.goal, (side, y + 91, 112))
            self.text(draw, (side + 132, y + 96), 'Prior full evaluation', 16, MUTED)
            self.text(draw, (side + 132, y + 124), f'{ep.historical_rate:.1f}%', 30)
            self.status(draw, ep, step, (side, y + 218), size=20)
            self.text(draw, (side, y + 250), self.step_label(ep, step), 17, MUTED)
            if step >= ep.final_step:
                self.text(draw, (side, y + 279), 'Holding final frame', 15, MUTED)
        elif w < 500:
            self.text(draw, (x + 18, y + 76), 'Prior full evaluation', 15, MUTED)
            self.text(draw, (x + 18, y + 98), f'{ep.historical_rate:.1f}%', 29)
            self.text(draw, (x + w - 96, y + 62), 'Goal', 14, MUTED)
            self.paste(canvas, ep.goal, (x + w - 96, y + 84, 64))
            self.text(draw, (x + 18, y + 135), 'Current observation', 14, MUTED)
            self.paste(canvas, ep.image(step), (x + (w - 256) // 2, y + 154, 256))
            self.status(draw, ep, step, (x + 18, y + 416))
            self.text(draw, (x + 18, y + 446), self.step_label(ep, step), 16, MUTED)
        else:
            self.text(draw, (x + 22, y + 79), 'Current observation', 15, MUTED)
            self.paste(canvas, ep.image(step), (x + 22, y + 105, 300))
            side = x + 348
            self.text(draw, (side, y + 79), 'Goal observation', 15, MUTED)
            self.paste(canvas, ep.goal, (side, y + 105, 128))
            self.text(draw, (side, y + 252), 'Prior full evaluation', 16, MUTED)
            self.text(draw, (side, y + 278), f'{ep.historical_rate:.1f}%', 30)
            self.status(draw, ep, step, (side, y + 335), size=18)
            self.text(draw, (side, y + 368), self.step_label(ep, step), 16, MUTED)

    def step_label(self, ep, step):
        current = min(step, ep.final_step)
        if ep.hz:
            return f'step {current}/{ep.final_step} · control {current / ep.hz:.1f}s'
        return f'motion step {current}/{ep.final_step}'

    def render(self, step, phase='motion'):
        width, height = self.clip.size
        canvas = Image.new('RGB', (width, height), BG)
        draw = ImageDraw.Draw(canvas)
        self.text(draw, (26, 16), 'LeWM  /  simulator rollout observations', 16, ACCENT)
        self.text(draw, (26, 43), self.clip.title, 32)
        self.text(draw, (26, 91), self.clip.description, 20, MUTED)
        n = len(self.episodes)
        if n == 1:
            ep = self.episodes[0]
            self.text(draw, (42, 143), 'Current observation · FP run', 22)
            self.paste(canvas, ep.image(step), (42, 180, 400))
            self.text(draw, (490, 143), 'Goal observation', 22)
            self.paste(canvas, ep.goal, (490, 180, 224))
            self.text(draw, (768, 183), 'Move the gray block and blue pusher', 25)
            self.text(draw, (768, 222), 'to match the goal observation.', 25)
            self.text(draw, (768, 289), 'Green shape: default environment marker.', 20, MUTED)
            self.text(draw, (768, 323), 'Success is judged by the goal observation.', 20, MUTED)
            self.status(draw, ep, step, (768, 402), size=25)
            self.text(draw, (768, 448), self.step_label(ep, step), 20, MUTED)
            self.text(draw, (768, 510), f'Prior full-eval success rate {ep.historical_rate:.1f}%', 21)
            self.text(draw, (768, 548), 'This clip is one separately recorded case', 18, MUTED)
        elif n == 4:
            for i, ep in enumerate(self.episodes):
                self.panel(canvas, draw, ep, step, (26 + (i % 2) * 628, 139 + (i // 2) * 350, 600, 330), compact=True)
        else:
            gap, margin = 18, 26
            w = (width - margin * 2 - gap * (n - 1)) // n
            for i, ep in enumerate(self.episodes):
                self.panel(canvas, draw, ep, step, (margin + i * (w + gap), 139, w, 474))
        footer_y = height - 84
        if phase == 'intro':
            caption = 'Start observation and goal are shown first. The first frame is the policy input injected from the dataset.'
        elif phase == 'outro':
            caption = 'Result of the selected case. The prior success rate comes from a separate full evaluation over 3 eval seeds × 50 episodes.'
        else:
            caption = 'New fixed-start run with the same start and goal. Success rate is not computed from the selected case alone.'
        self.text(draw, (26, footer_y), caption, 19, MUTED, max_width=1228)
        timing = (f'Same {self.speed:g}× playback for all conditions · environment control time shown · not an inference-speed comparison'
                  if self.episodes[0].hz else
                  f'Same {self.speed:g}× for all conditions · 1 step = 1/{self.fps} s playback · physical time unverified')
        self.text(draw, (26, height - 50), timing, 18, MUTED)
        if any(ep.panel.condition.startswith('pusht') for ep in self.episodes):
            self.text(draw, (26, height - 25),
                      'Goal: gray block and blue pusher state in the goal observation. The green T is a default environment marker.', 16, MUTED)
        self.text(draw, (width - 170, 18), f'Case {self.episodes[0].index:02d} / 50', 16, MUTED)
        return canvas


def encode(composer, output, fps, speed, intro_s, outro_s):
    import imageio.v2 as imageio
    source_hz, motion_count = playback(composer.episodes, fps, speed)
    intro_count, outro_count = round(intro_s * fps), round(outro_s * fps)
    final_step = max(ep.final_step for ep in composer.episodes)
    with imageio.get_writer(str(output), fps=fps, codec='libx264',
                            macro_block_size=16, ffmpeg_params=['-crf', '18', '-preset', 'medium', '-threads', '1']) as writer:
        initial = np.asarray(composer.render(0, 'intro'))
        for _ in range(intro_count):
            writer.append_data(initial)
        for i in range(motion_count):
            step = min(final_step, int(i / fps * source_hz * speed + 1e-9))
            writer.append_data(np.asarray(composer.render(step)))
        final = np.asarray(composer.render(final_step, 'outro'))
        for _ in range(outro_count):
            writer.append_data(final)
    return dict(fps=fps, source_step_hz=source_hz,
                source_clock='environment_control_hz' if composer.episodes[0].hz else 'presentation_steps_only',
                playback_speed=speed, motion_frames=motion_count,
                intro_frames=intro_count, outro_frames=outro_count,
                duration_s=(intro_count + motion_count + outro_count) / fps,
                frame_policy='repeat/hold raw frames; no interpolation; hold each finished episode at its final frame',
                physical_duration_s=final_step / source_hz if composer.episodes[0].hz else None)


def main():
    ap = argparse.ArgumentParser(__doc__)
    ap.add_argument('--workspace', type=Path, required=True)
    ap.add_argument('--validate-only', action='store_true')
    ap.add_argument('--output-dir', type=Path)
    ap.add_argument('--bundle', type=Path, default=ROOT / 'reproduction/20261216-video-prep/bundle.json')
    ap.add_argument('--index', type=int, default=0)
    ap.add_argument('--speed', type=float, default=0.5)
    ap.add_argument('--reacher-speed', type=float, default=0.1,
                    help='Reacher has 50-Hz controls; slow all its panels equally for inspection')
    ap.add_argument('--fps', type=int, default=15)
    ap.add_argument('--intro-seconds', type=float, default=3.)
    ap.add_argument('--outro-seconds', type=float, default=3.)
    ap.add_argument('--font', type=Path, default=FONT)
    ap.add_argument('--clips', nargs='+', choices=tuple(CLIPS), default=list(CLIPS))
    args = ap.parse_args()
    if args.index < 0 or args.index >= 50 or not 0 < args.speed <= 2 or not 0 < args.reacher_speed <= 2:
        ap.error('index must be in [0,49], and speed must be in (0,2]')
    if not 1 <= args.fps <= 15 or min(args.intro_seconds, args.outro_seconds) < 0:
        ap.error('fps must be in [1,15]; intro/outro seconds must be nonnegative')
    if not args.font.is_file():
        raise FileNotFoundError(f'font not found: {args.font}; supply --font')
    work = args.workspace.expanduser().resolve()
    output = args.output_dir.expanduser().resolve() if args.output_dir else work / 'videos'
    if output.exists():
        raise FileExistsError(f'will not overwrite existing output directory: {output}')
    bundle = read_json(args.bundle)
    rates = {c['id']: c['mean_success_rate_percent'] for c in bundle['conditions']}
    prepared = []
    for key in args.clips:
        clip = CLIPS[key]
        episodes = [Episode(work, panel, args.index, rates[panel.condition]) for panel in clip.panels]
        validate_pairing(episodes)
        prepared.append((clip, episodes))
    if args.validate_only:
        print(json.dumps(dict(validated_clips=[clip.name for clip, _ in prepared],
                              evaluation_index=args.index, initial_physics_and_observations_match=True)))
        return
    output.mkdir(parents=True, exist_ok=False)
    (output / 'stills').mkdir()
    manifest = dict(schema_version=1, workspace=str(work), selection=dict(
        evaluation_index=args.index, rule='Explicit zero-based position in original seed-42 full list of 50 starts; no outcome-based automatic selection'),
        bundle=dict(path=str(args.bundle.resolve()), sha256=sha256(args.bundle)),
        historical_rates_note='Separate historical evaluation: 3 seeds x 50 episodes; never estimated from selected clips',
        observation_note='Frame 0 is dataset-injected policy observation; subsequent frames are actual EnvPool.step observations',
        candidate_rng_note='New subset evaluation uses a different CEM batch shape than old 50-env evaluation; old action candidates are not replayed',
        clips=[], all_candidate_outcomes=[])
    all_panels = {p.run: p for clip, _ in prepared for p in clip.panels}
    manifest['all_candidate_outcomes'] = candidate_outcomes(work, all_panels.values(), args.index)
    for clip, episodes in prepared:
        print('RENDER', clip.name, flush=True)
        speed = args.reacher_speed if clip.name == '05_reacher' else args.speed
        composer = Composer(clip, episodes, args.font, speed, args.fps)
        video = output / f'{clip.name}.mp4'
        timing = encode(composer, video, args.fps, speed, args.intro_seconds, args.outro_seconds)
        poster = output / f'{clip.name}.png'
        composer.render(max(e.final_step for e in episodes), 'outro').save(poster)
        still = output / 'stills' / f'{clip.name}_initial.png'
        composer.render(0, 'intro').save(still)
        manifest['clips'].append(dict(name=clip.name, title=clip.title, dimensions=list(clip.size),
            **timing, video=video.name, video_sha256=sha256(video),
            poster=poster.name, poster_sha256=sha256(poster),
            initial_still=str(still.relative_to(output)), initial_still_sha256=sha256(still),
            sources=[e.audit() for e in episodes]))
        (output / 'manifest.json').write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + '\n')
    print(f'Completed {len(prepared)} clips: {output}', flush=True)


if __name__ == '__main__':
    main()
