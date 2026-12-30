"""Any speed curve with real in-between frames (RIFE): give the source time of every output frame, get the pictures.

  from studio.retime import retime, curve;  retime('src.mp4', times, 'dir', size=(1920, 880))  -> dir/000000.png ...
  python -m studio.retime src.mp4 --keys "0:5.30 6:5.38 60:5.62 144:6.05" --out dir      output frame : source second
Whole source frames are taken as they are, everything between them is made by RIFE at the exact moment. About 3 s of CPU per new frame.
Source frames that repeat the one before are skipped, so a stutter in the recording does not get slowed down with it.
Where the recorder ran at 40 fps (every third picture shown twice) the pictures go back to their true moments: the one that is repeated belongs
half a frame later. Whole-speed frames from such a stretch need this too, or the motion limps.
"""
import argparse, os, shutil, subprocess, tempfile, time
from concurrent.futures import ThreadPoolExecutor
import cv2, numpy as np
from . import HOME
from .video import frames


def curve(keys, n):
    """Smooth monotone curve through (output frame, source second) keys; straight ends keep their speed."""
    k = np.array(sorted(keys), float); x, y = k[:, 0], k[:, 1]; h = np.diff(x); d = np.diff(y) / h; m = np.r_[d[0], [0 if a * b <= 0 else 2 * a * b / (a + b) for a, b in zip(d[:-1], d[1:])], d[-1]]; q = np.arange(n); i = np.clip(np.searchsorted(x, q, 'right') - 1, 0, len(h) - 1); u = (q - x[i]) / h[i]
    return y[i] * (1 + 2 * u) * (1 - u) ** 2 + h[i] * m[i] * u * (1 - u) ** 2 + y[i + 1] * u * u * (3 - 2 * u) + h[i] * m[i + 1] * u * u * (u - 1)


def retime(src, times, out, size=(1920, 1080), fps=60, vf=None, jobs=4, start=0):
    times = np.asarray(times, float); W, H = size; f0 = int(np.floor(times.min() * fps + 1e-3)); f1 = int(np.ceil(times.max() * fps - 1e-3)) + 1; os.makedirs(out, exist_ok=True); tool = f'{HOME}/rife'; t0 = time.time(); made = 0
    with tempfile.TemporaryDirectory(dir=out) as d:
        good, last = [], None
        for k, f in enumerate(frames(src, W, H, max(f0 / fps - .25 / fps, 0), f1 - f0 + 1, vf, fps=fps)):
            g = cv2.resize(f, (320, 180), interpolation=cv2.INTER_AREA).astype(np.int16)
            if last is not None and np.abs(g - last).mean() < .05: continue
            cv2.imwrite(f'{d}/{f0 + k}.png', f[..., ::-1], [cv2.IMWRITE_PNG_COMPRESSION, 1]); good.append(f0 + k); last = g
        good = np.array(good); at = good.astype(float); r = good[:-1][np.diff(good) == 2]; at[np.isin(good, [k for k in r if k - 3 in r or k + 3 in r])] += .5
        def one(i):
            q = times[i] * fps; j = int(np.clip(np.searchsorted(at, q + 1e-6, 'right') - 1, 0, len(good) - 1)); i1 = min(j + 1, len(good) - 1); a, b = good[j], good[i1]; u = 0 if a == b else min(max((q - at[j]) / (at[i1] - at[j]), 0), 1); o = f'{out}/{start + i:06d}.png'
            if u < .04 or u > .96: shutil.copyfile(f'{d}/{a if u < .5 else b}.png', o); return 0
            subprocess.run([f'{tool}/rife-ncnn-vulkan', '-0', f'{d}/{a}.png', '-1', f'{d}/{b}.png', '-o', o, '-s', f'{u:.4f}', '-m', f'{tool}/rife-v4.6', '-g', '-1', '-j', '1:1:1'], check=True, capture_output=True); return 1
        with ThreadPoolExecutor(jobs) as p: made = sum(p.map(one, range(len(times))))
    print(f'{len(times)} frames, {made} made by RIFE, {time.time() - t0:.0f}s -> {out}'); return len(times)


if __name__ == '__main__':
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); a.add_argument('src'); a.add_argument('--keys', required=True); a.add_argument('--out', required=True); a.add_argument('--size', default='1920x1080'); o = a.parse_args(); k = [tuple(float(v) for v in x.split(':')) for x in o.keys.split()]; retime(o.src, curve(k, int(k[-1][0]) + 1), o.out, tuple(int(v) for v in o.size.split('x')))
