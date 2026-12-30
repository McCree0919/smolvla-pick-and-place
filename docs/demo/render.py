"""Compose the 78-second demo from the recorded and verified MuJoCo views."""
import argparse
from functools import lru_cache
import json
from pathlib import Path
import subprocess
import sys

sys.path.insert(0, str(Path.cwd() / '.deps'))
import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw, ImageFont

W, H, FPS = 1600, 900, 20
N = 78 * FPS
BG = '#0a2235'
INK = '#102e46'
LIGHT = '#f3f8fc'
MINT = '#64ebc8'
GOLD = '#ffbf6a'
MUTED = '#b6cadb'
LINE = '#32506a'
FONTS = dict(regular='segoeui.ttf', bold='segoeuib.ttf', medium='seguisb.ttf',
             mono='consola.ttf', heavy='seguibl.ttf')


@lru_cache(None)
def font(size, face):
    return ImageFont.truetype(str(args.fonts / FONTS[face]), size)


def line(x, y, value, size, color=LIGHT, style='regular', align='left', limit=None):
    f = font(size, style)
    width = draw.textlength(value, font=f)
    if limit is not None and width > limit:
        raise ValueError((value, width, limit))
    if align == 'right':
        x -= width
    elif align == 'center':
        x -= width / 2
    if x < 0 or x + width > W:
        raise ValueError((value, x, width))
    draw.text((round(x), y), value, font=f, fill=color, anchor='ls')


def clip_step(label, u):
    return min(meta[label]['steps'], int(u))


@lru_cache(14)
def source(label, u, camera):
    with Image.open(args.frames / label / f'{camera}{u:03}.jpg') as im:
        return im.convert('RGB')


def video(label, u, x, y, w, h, camera='', center=(.5, .435), zoom=1):
    im = source(label, clip_step(label, u), camera)
    k = min(im.width / w, im.height / h) / zoom
    a, b = w * k, h * k
    x0 = max(0, min(im.width - a, im.width * center[0] - a / 2))
    y0 = max(0, min(im.height - b, im.height * center[1] - b / 2))
    canvas.paste(im.resize((w, h), Image.Resampling.BILINEAR,
                           box=(x0, y0, min(im.width, x0 + a), min(im.height, y0 + b))), (x, y))


def tag(x, y, text, color=LIGHT):
    width = round(draw.textlength(text, font(21, 'mono')))
    draw.rounded_rectangle((x, y, x + width + 30, y + 40), 7, fill=BG)
    line(x + 15, y + 27, text, 21, color, 'mono')


def header(kicker, title, context):
    draw.rectangle((48, 35, 79, 40), fill=MINT)
    line(94, 45, kicker, 23, MINT, 'mono')
    line(1550, 45, context, 23, MUTED, 'mono', 'right')
    line(46, 113, title, 52, LIGHT, 'bold')


def hero(u, cover=False):
    video('bottle', u, 0, 0, W, H, 'h')
    canvas.paste(BG, (0, 0, W, H), shade)
    draw.rectangle((80, 130, 135, 137), fill=MINT)
    line(155, 142, 'ROBOT MANIPULATION    /    MUJOCO', 26, MINT, 'mono')
    line(70, 315, 'SmolVLA', 126, LIGHT, 'heavy')
    line(76, 403, 'Pick and place', 71, LIGHT, 'medium')
    line(80, 497, 'One GPU. Two cameras.', 37)
    line(80, 548, 'Fifteen objects in simulation.', 37)
    if cover:
        draw.rounded_rectangle((80, 652, 495, 731), 40, fill=MINT)
        draw.polygon([(116, 675), (116, 708), (142, 692)], fill=BG)
        line(161, 702, 'Watch demo', 30, BG, 'bold')
        line(457, 701, '01:18', 27, BG, 'mono', 'right')
    else:
        line(80, 716, 'LIBERO-Object  /  Franka Panda', 29, MINT, 'medium')
        line(80, 763, 'Fine-tuned on a single RTX 5080', 28, MUTED)


def system(j):
    header('CONTROL LOOP', 'From a language instruction to a grasp', '20 HZ    /    TWO RGB VIEWS')
    video('cereal', j, 48, 150, 774, 659)
    video('cereal', j, 837, 150, 350, 350, 'w')
    tag(66, 169, 'FIXED')
    tag(855, 169, 'WRIST')
    line(1222, 202, 'HAND HEIGHT', 23, MINT, 'mono')
    z = state['cereal'][:, 2] * 1000
    line(1218, 282, f'{round(z[j])} mm', 62, LIGHT, 'bold')
    for y in [320, 388, 456]:
        draw.line((1224, y, 1546, y), LINE, 2)
    pts = [(1224 + 2 * i, round(456 - zv * .37)) for i, zv in enumerate(z[:j+1])]
    draw.line(pts, MINT, 4)
    x, y = pts[-1]
    draw.ellipse((x-6, y-6, x+6, y+6), fill=MINT)
    for i, (title, text) in enumerate([
            ('SmolVLA', 'proposes a 50-step action plan.'),
            ('A learned model', 'forecasts motion for nine grasps.'),
            ('Control rules', 'adjust the reach, grip and release.')]):
        y = 586 + i * 86
        line(858, y, f'0{i+1}', 25, MINT if i < 2 else GOLD, 'mono')
        line(917, y, title, 31, LIGHT, 'bold')
        line(917, y + 36, text, 28, MUTED)
    line(48, 862, '“Pick up the cereal box and place it in the basket.”', 29, LIGHT, 'medium')
    line(1550, 862, f'STEP {j:03} / 159', 24, MUTED, 'mono', 'right')


PAIRS = {
    'lemon': ('08', 'Lemon  /  Close the fingers lower', 'LEMON',
              'Original target', 'Adaptive height', '31 / 64', '62 / 64',
              'On the left, the fingers close above the lemon.',
              'The controller lowers the grasp target from 76 mm to 11 mm in this trial.'),
    'box': ('08', 'Cereal box  /  Approach from above', 'CEREAL BOX',
            'Direct approach', 'Overhead approach', '45 / 64', '61 / 64',
            'The direct approach can tip the box before the gripper closes.',
            'The arm moves above tall objects before it descends.'),
    'rim': ('09', 'Cereal box  /  Recover a stalled descent', 'CEREAL BOX',
            'Original descent', 'Height correction', '58 / 64', '59 / 64',
            'In both trials, the gripper stalls above the basket.',
            'The controller raises the target 48 mm above the stall before opening.'),
    'bread': ('10', 'Bread  /  Center the grasp', 'BREAD',
              'Original grasp', 'Centered grasp', '125 / 128', '128 / 128',
              'On the left, the bread slips out during transport.',
              'Moving the grasp 24 mm along the depth axis keeps the bread in hand.'),
}


def pair(key, j):
    stage, title, _, left, right, base, change, first, second = PAIRS[key]
    a, b = key + '_before', key + '_after'
    m = meta[a]
    panel = 'REGRESSION' if key == 'bread' else 'FOCUS'
    header(f'STAGE {stage}    /    MATCHED START', title,
           f"TASK {m['task']:02}    /    LAYOUT {m['init']:02}    /    SEED {m['seed']}")
    u = 92 + j // 2 if key == 'rim' else j
    for x, label, text, count, color in [
            (48, a, left, base, GOLD), (812, b, right, change, MINT)]:
        if key == 'rim':
            video(label, u, x, 151, 740, 520, center=(.223, .309), zoom=1.73)
        else:
            video(label, u, x, 151, 740, 520)
        draw.rectangle((x, 146, x + 739, 151), fill=color)
        tag(x + 16, 168, text.upper(), color)
        end = clip_step(label, u)
        if u >= meta[b]['steps']:
            tag(x + 16, 614, 'FINAL OUTCOME  /  ' + ('SUCCESS' if meta[label]['success'] else 'MISS'), color)
        else:
            tag(x + 16, 614, f'STEP {end:03}' + ('   0.5x' if key == 'rim' else ''))
        line(x, 734, f'{panel}   /   SUCCESSES', 24, MUTED, 'mono')
        line(x + 736, 739, count, 45, color, 'bold', 'right')
    draw.line((48, 775, 1552, 775), LINE, 2)
    line(800, 844, first if j < 95 else second, 34, LIGHT, 'medium', 'center', 1510)


def limit(j):
    header('STAGE 09    /    FAILURE CASE', 'A higher release can still miss', 'TASK 07    /    LAYOUT 05    /    SEED 42')
    u = 141 + j
    video('rim_limit', u, 48, 150, 767, 690, center=(.20, .347), zoom=1.68)
    tag(66, 169, f'STEP {u:03} / 280', GOLD)
    line(876, 235, 'CEREAL BOX    /    PLACEMENT', 24, GOLD, 'mono')
    line(873, 320, 'The fingers open.', 52, LIGHT, 'bold')
    line(873, 381, 'The box stays upright.', 52, LIGHT, 'bold')
    line(877, 465, 'The simulator never signals success', 33, MUTED)
    line(877, 511, 'before the 280-step limit.', 33, MUTED)
    draw.line((877, 583, 1552, 583), LINE, 2)
    line(877, 658, 'RELEASE TIMING    /    FOCUS TEST', 23, MINT, 'mono')
    line(875, 741, '122 / 128', 65, LIGHT, 'bold')
    line(877, 807, 'Same total with a 150 ms delay.', 34, LIGHT, 'medium')


def wrist(j):
    header('STAGE 10    /    WRIST CAMERA', 'Does a slower carry help?', 'BREAD    /    SEPARATE FOCUS TEST')
    for i, k in enumerate(('before', 'after')):
        x = 48 + 461 * i
        video('bread_' + k, 36 + j * 2 // 3, x, 185, 445, 445, 'w')
        tag(x + 14, 201, 'ORIGINAL' if not i else 'CENTERED', MINT if i else GOLD)
    line(1012, 226, 'SUCCESSFUL TRIALS', 24, MINT, 'mono')
    for i, (title, value) in enumerate([('Original', 121), ('Speed cap', 121),
                                        ('Centered', 128), ('Both', 128)]):
        y = 307 + 96 * i
        color = MINT if value == 128 else LIGHT
        line(1012, y, title, 31, LIGHT, 'medium')
        line(1550, y, f'{value} / 128', 35, color, 'bold', 'right')
        draw.rectangle((1012, y + 22, 1550, y + 30), LINE)
        draw.rectangle((1012, y + 22, 1012 + round(538 * value / 128), y + 30), color)
    line(48, 680, 'Matched wrist views from the previous trial', 25, MUTED)
    draw.line((48, 730, 1552, 730), LINE, 2)
    line(800, 816, 'Centering recovered seven trials. The speed cap added no wins.',
         37, LIGHT, 'medium', 'center', 1504)


def summary(j):
    header('STAGE 10    /    FINAL REGRESSION', 'Five transfer objects, two checkpoints', 'LIBERO-OBJECT    /    SIMULATION')
    line(47, 324, '98.13%', 146, MINT, 'heavy')
    line(53, 388, '628 of 640 transfer trials', 41, LIGHT, 'bold')
    line(54, 446, '625 succeeded before centering.', 31, MUTED)
    draw.line((54, 500, 766, 500), LINE, 2)
    line(54, 562, '10 NATIVE TASKS    /    SAME STARTS', 24, MINT, 'mono')
    for i, txt in enumerate(['Normal grasp', 'Closure delayed 14 steps']):
        y = 635 + 84 * i
        line(52, y, txt, 32, LIGHT, 'medium')
        line(765, y, '320 / 320', 38, LIGHT, 'bold', 'right')
    for i, name in enumerate(('can', 'lemon', 'cereal', 'bread_after')):
        x, y = 834 + 367 * (i % 2), 154 + 313 * (i // 2)
        video(name, j, x, y, 351, 297)
    draw.line((48, 795, 1552, 795), LINE, 2)
    line(48, 853, 'Success ends the episode at the first basket signal. Stability after release is untested.',
         32, MUTED, 'medium', limit=1504)


def frame(n, cover=False):
    global canvas, draw
    canvas = Image.new('RGB', (W, H), BG)
    draw = ImageDraw.Draw(canvas)
    if n < 150:
        hero(n, cover)
    elif n < 310:
        system(n - 150)
    elif n < 500:
        pair('lemon', n - 310)
    elif n < 690:
        pair('box', n - 500)
    elif n < 890:
        pair('rim', n - 690)
    elif n < 1030:
        limit(n - 890)
    elif n < 1230:
        pair('bread', n - 1030)
    elif n < 1370:
        wrist(n - 1230)
    else:
        summary(n - 1370)
    if not cover:
        draw.rectangle((0, 894, W, 899), LINE)
        draw.rectangle((0, 894, round(W * (n + 1) / N), 899), MINT)
    return canvas


def encode(dest):
    cmd = [imageio_ffmpeg.get_ffmpeg_exe(), '-v', 'error', '-y', '-f', 'rawvideo',
           '-pix_fmt', 'rgb24', '-s', f'{W}x{H}', '-framerate', str(FPS), '-i', 'pipe:0',
           '-an', '-vcodec', 'libx264', '-threads', '6', '-preset', 'medium',
           '-crf', '18', '-pix_fmt', 'yuv420p', '-movflags', '+faststart',
           '-metadata', 'title=SmolVLA | Pick and place in MuJoCo', str(dest)]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
        with proc.stdin:
            for n in range(N):
                if n % 200 == 0:
                    print(f'{n}/{N}', flush=True)
                proc.stdin.write(frame(n).tobytes())
        if proc.wait():
            raise RuntimeError('Movie encoding failed')
    print(dest, dest.stat().st_size, 'bytes')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--frames', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True, help='Media output directory')
    parser.add_argument('--fonts', type=Path, default=Path('C:/Windows/Fonts'))
    parser.add_argument('--preview', action='store_true', help='Write review stills instead of MP4')
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    meta = {p.parent.name: json.loads(p.read_bytes()) for p in args.frames.glob('*/clip.json')}
    for key in PAIRS:
        if meta[key + '_before']['initial_hash'] != meta[key + '_after']['initial_hash']:
            raise ValueError(f'Mismatched initial state for {key}')
    state = {k: np.load(args.frames / k / 'telemetry.npz')['state'] for k in meta}
    shade = Image.new('L', (W, 1))
    shade.putdata([round(245 / (1 + np.exp((x - 732) / 94))) for x in range(W)])
    shade = shade.resize((W, H))
    frame(105, True).save(args.out / 'demo-poster.jpg', quality=94, subsampling=0)
    if args.preview:
        for t in [25, 183, 275, 386, 478, 553, 674, 773, 861, 998, 1093, 1151, 1209,
                  1257, 1353, 1475, 1559]:
            frame(t).save(args.out / f'{t:04}.jpg', quality=92)
    else:
        encode(args.out / 'smolvla-demo.mp4')
