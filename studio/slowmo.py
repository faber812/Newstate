"""AI slow motion (RIFE): real in-between frames instead of repeated or blended ones.

  python -m studio.slowmo src.mp4 --in 31.2 --len 0.5 --factor 4 --out slow.mp4
About 3 s of CPU per new 1080p frame, so use it on the best kill, not on everything.
Repeated frames in the recording are dropped first: they are what makes slow motion stutter.
"""
import argparse, glob, os, subprocess, tempfile, time
import cv2, numpy as np
from . import HOME
from .video import Writer, frames, probe


def slowmo(src, t0, length, factor, out, size=(1920, 1080), fps=60, vf=None):
    W, H = size; pr = probe(src); tool = f'{HOME}/rife'; t = time.time()
    with tempfile.TemporaryDirectory() as d:
        os.makedirs(f'{d}/i'); os.makedirs(f'{d}/o'); last = None; k = 0
        for f in frames(src, W, H, t0, int(length * pr['fps']) + 1, vf):
            g = cv2.resize(f, (320, 180), interpolation=cv2.INTER_AREA).astype(np.int16)
            if last is not None and np.abs(g - last).mean() < .25: continue
            cv2.imwrite(f'{d}/i/{k:06d}.png', f[..., ::-1]); last = g; k += 1
        n = int(round(length * fps * factor))
        subprocess.run([f'{tool}/rife-ncnn-vulkan', '-i', f'{d}/i', '-o', f'{d}/o', '-m', f'{tool}/rife-v4.6', '-n', str(n), '-g', '-1', '-j', '1:4:2', '-f', '%06d.png'], check=True, capture_output=True); w = Writer(out, W, H, fps); p = sorted(glob.glob(f'{d}/o/*.png'))
        for x in p: w(cv2.imread(x)[..., ::-1])
        w.close()
    print(f'{k} real frames -> {len(p)} frames, {len(p) / fps:.2f}s, took {time.time() - t:.0f}s -> {out}')


if __name__ == '__main__':
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); a.add_argument('src'); a.add_argument('--in', dest='i', type=float, default=0); a.add_argument('--len', type=float, default=.5); a.add_argument('--factor', type=float, default=4); a.add_argument('--out', default='slow.mp4'); o = a.parse_args(); slowmo(o.src, o.i, o.len, o.factor, o.out)
