"""Recompose two saved SO101 demos with English overlays; no simulation rerun.

Usage: python compose_english_videos.py --project PATH --out PATH
The original raw videos, trajectories, metrics, and existing demos are read-only.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw, ImageFont

FONT = 'C:/Windows/Fonts/arial.ttf'
BG = '#0e1825'
MINT = '#5bdfbd'
FONTS = {}


def font(size):
    if size not in FONTS:
        FONTS[size] = ImageFont.truetype(FONT, size)
    return FONTS[size]


def label(draw, xy, text, size, color='white', max_width=None):
    assert text.isascii(), text
    f = font(size)
    bounds = draw.textbbox(xy, text, font=f)
    if max_width is not None:
        assert bounds[2] - bounds[0] <= max_width, (text, bounds, max_width)
    assert bounds[2] <= 1280 and bounds[3] <= 720, (text, bounds)
    draw.text(xy, text, font=f, fill=color)


def writer(path, fps):
    return imageio.get_writer(path, fps=fps, codec='libx264', quality=8,
        macro_block_size=1, ffmpeg_params=['-movflags', '+faststart'])


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def kobe_overlay(rgb, index, report, slow=False):
    t = (index + 1) / 60
    image = Image.fromarray(rgb)
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 0, 1280, 90), fill=BG)
    label(draw, (22, 10), 'SO101 | Kobe-Inspired Pick-and-Throw', 29, max_width=1236)
    label(draw, (23, 51),
        f'Physics simulation | Ball-to-cup distance: {report["ball_to_cup_xy_m"] * 100:.1f} cm | t = {t:.2f} s',
        21, '#b4d5e5', 1236)
    flight_start = report['flight_start_s'] or report['release_command_s']
    if t < 1.8:
        phase = 'Approach the ball and close the gripper'
    elif t < 4.5:
        phase = 'Pick up the ball and hold it steady'
    elif t < 6.5:
        phase = 'Raise the ball to the shooting position'
    elif t < 7.6:
        phase = 'Prepare the Kobe-inspired arm motion'
    elif t < flight_start:
        phase = 'Extend the arm and release the ball'
    elif t < flight_start + report['flight_duration_s']:
        phase = 'Ball in free flight'
    elif t < 10.4:
        phase = 'Cup entry and settling' if report['retained_2s'] else 'Landing / missed cup'
    else:
        phase = 'Success: picked up, thrown, and retained for 2 s' if report['success'] else 'Full-task success criteria not met'
    draw.rounded_rectangle((18, 648, 780, 706), radius=8, fill=BG)
    label(draw, (32, 660), phase, 23, MINT if report['success'] else '#efc26e', 734)
    draw.rectangle((1000, 401, 1264, 438), fill=BG)
    label(draw, (1012, 407), 'Cup view | same scene', 19, max_width=240)
    if slow:
        draw.rounded_rectangle((18, 112, 460, 165), radius=8, fill=BG)
        label(draw, (34, 123), 'Release-to-cup replay | 0.25x speed', 23, '#ffd580', 410)
    return np.asarray(image)


def compose_kobe(project, out):
    folder = project / 'artifacts/kobe_throw/run_001/demos'
    source = folder / 'raw_500000.mp4'
    report_path = folder / 'episode_500000.json'
    report = json.loads(report_path.read_text())
    assert report['success'] and report['retained_2s']
    target = out / 'SO101_Kobe_pickup_throw_far_cup_EN.mp4'
    reader = imageio.get_reader(source)
    slow = []
    count = 0
    with writer(target, 60) as video:
        for index, rgb in enumerate(reader):
            frame = kobe_overlay(rgb, index, report)
            video.append_data(frame)
            count += 1
            if index in (0, 430, 486, 705):
                Image.fromarray(frame).save(out / f'kobe_EN_frame_{index}.png')
            if 7.25 <= (index + 1) / 60 <= 8.65:
                slow.append((index, rgb))
        assert count == 720, count
        for index, rgb in slow:
            frame = kobe_overlay(rgb, index, report, slow=True)
            for _ in range(4):
                video.append_data(frame)
                count += 1
            if index == 486:
                Image.fromarray(frame).save(out / 'kobe_EN_slow_motion.png')
    reader.close()
    assert count == 1060, count
    return {'output': target.name, 'title': 'SO101 | Kobe-Inspired Pick-and-Throw',
        'frames': count, 'fps': 60, 'seconds': count / 60, 'size': [1280, 720],
        'source': str(source), 'source_sha256': digest(source),
        'metrics_sha256': digest(report_path), 'output_sha256': digest(target)}


def compose_asap(project, out):
    sys.path.insert(0, str(project))
    from kinematics import Kinematics
    kin = Kinematics()
    def points(q):
        bodies = kin.fk(q)
        centers = np.array([(bodies[i] @ np.r_[joint['p0'], 1])[:3]
            for i, joint in enumerate(kin.spec)])
        return np.array([centers[1], centers[2], centers[3], kin.tip(q)])
    def bone_panel(draw, ref, actual):
        origin = np.array([1115, 701])
        for q, color, width in [(ref, '#9ca6b6', 5), (actual, '#39d5b0', 2)]:
            xyz = points(q) - np.array([0, 0, .04])
            pts = [(int(origin[0] + (x-y)*250), int(origin[1] - (z-.25*(x+y))*200))
                for x, y, z in xyz]
            draw.line(pts, fill=color, width=width)
            for x, y in pts:
                draw.ellipse((x-3, y-3, x+3, y+3), fill=color)
    folder = project / 'artifacts/asap/run_001/demos'
    metrics_path = folder / 'metrics.json'
    metrics = json.loads(metrics_path.read_text())
    target = out / 'SO101_ASAP_Kobe_comparison_EN.mp4'
    sources = []
    count = 0
    with writer(target, 30) as video:
        for seed in (500000, 500001, 500002):
            old_path = folder / f'pretrain_{seed}.mp4'
            new_path = folder / f'finetune_{seed}.mp4'
            sources.extend([{'path':str(p), 'sha256':digest(p)} for p in (old_path, new_path)])
            old = imageio.get_reader(old_path)
            new = imageio.get_reader(new_path)
            data = np.load(folder / f'finetune_{seed}.npz', allow_pickle=False)
            before = next(r for r in metrics if r['seed'] == seed and r['stage'] == 'pretrain')
            after = next(r for r in metrics if r['seed'] == seed and r['stage'] == 'finetune')
            local_count = 0
            for index, (b, c) in enumerate(zip(old, new, strict=True)):
                canvas = Image.new('RGB', (1280, 720), BG)
                canvas.paste(Image.fromarray(b).resize((640, 480)), (0, 90))
                canvas.paste(Image.fromarray(c).resize((640, 480)), (640, 90))
                draw = ImageDraw.Draw(canvas)
                label(draw, (24, 13), 'SO101 | Kobe Arm Motion: Before and After Adaptation', 27, max_width=1232)
                label(draw, (24, 52), f'Before adaptation | RMSE: {before["mean_rmse_deg"]:.2f} deg', 22, '#d1d7e1', 600)
                label(draw, (665, 52), f'After adaptation | RMSE: {after["mean_rmse_deg"]:.2f} deg', 22, '#39d5b0', 590)
                label(draw, (24, 588), 'ASAP-inspired workflow | Synthetic target dynamics | Pose tracking only', 20, '#e0e6ee', 960)
                label(draw, (24, 621), f'Seed: {seed} | t = {(2*index+1)/60:.2f} s | 60 Hz policy / 240 Hz physics', 19, '#b0bdce', 950)
                label(draw, (24, 653), 'Delta model used in fine-tuning; policy alone in both target-simulation runs.', 18, '#b0bdce', 950)
                label(draw, (1000, 584), 'Reference / actual', 18, '#b0bdce', 256)
                bone_panel(draw, data['reference'][index*2, 0], data['q'][index*2+1, 0])
                draw.line((640, 90, 640, 570), fill='#25364c', width=2)
                video.append_data(np.asarray(canvas))
                count += 1
                local_count += 1
                if index in (15, 60, 95) and seed == 500000:
                    canvas.save(out / f'asap_EN_frame_{index}.png')
            assert local_count == 120, (seed, local_count)
            old.close(); new.close(); data.close()
    assert count == 360, count
    return {'output':target.name, 'title':'SO101 | Kobe Arm Motion: Before and After Adaptation',
        'frames':count, 'fps':30, 'seconds':count/30, 'size':[1280,720],
        'sources':sources, 'metrics_sha256':digest(metrics_path), 'output_sha256':digest(target)}


def validate(out, results):
    for result in results:
        reader = imageio.get_reader(out / result['output'])
        meta = reader.get_meta_data()
        count = 0
        for frame in reader:
            assert frame.shape == (720,1280,3)
            count += 1
        reader.close()
        assert count == result['frames']
        assert meta['fps'] == result['fps']
        assert abs(meta['duration'] - result['seconds']) < .02
        result['decoded_frame_count'] = count
        result['validation'] = 'All output frames decoded; size, fps, and duration match.'


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--project', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    results = []
    for fn in (compose_asap, compose_kobe):
        results.append(fn(args.project, args.out))
        print('CREATED', results[-1]['output'], flush=True)
    validate(args.out, results)
    (args.out / 'english_video_manifest.json').write_text(json.dumps({
        'method':'Recomposition of saved raw simulation frames with English text; no new training or rollout.',
        'videos':results}, indent=2), encoding='utf-8')
    print('VERIFIED', json.dumps([{k:r[k] for k in ('output','frames','fps','seconds')} for r in results]), flush=True)
