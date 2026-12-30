"""Assemble the picture from a shot list. Every length is counted in frames, so sound never drifts.

  python -m studio.cut shots.json --out cut.mp4 [--audio mix.wav --master] [--scale 0.5]
shots.json: {"fps":60,"size":[1920,1080],"shots":[
  {"src":"src.mp4","in":31.20,"frames":96},
  {"src":"src.mp4","in":40.00,"frames":60,"speed":[[0,1.0],[0.4,0.35],[1,1.0]]},   speed ramp over the shot (0..1)
  {"src":"flight.mp4","in":0,"frames":150,"join":8},                               join: cross-blend N frames with the shot before
  {"src":"src.mp4","in":52.1,"frames":170,"cloud_in":30,"cloud_out":36}            come out of a cloud / sink into one, by depth
]}
The whole source frame is stretched to `size`: nothing is ever cropped.
"""
import argparse, json
import cv2, numpy as np
from .video import Writer, frames, probe


def shot(s, W, H, fps):
    pr = probe(s['src']); r = pr['fps']; n = s['frames']; sp = s.get('speed', 1.0)
    v = np.full(n, float(sp)) if np.isscalar(sp) else np.interp(np.linspace(0, 1, n), [k[0] for k in sp], [k[1] for k in sp]); pos = np.r_[0, np.cumsum(v)[:-1]] * r / fps
    it = frames(s['src'], W, H, s.get('in', 0), int(pos[-1]) + 3); cur = -1; a = b = None
    def nxt():
        nonlocal a, b, cur; a, b = b, next(it, b); cur += 1
    nxt()
    if b is None: raise SystemExit(f"{s['src']}: no picture at {s.get('in', 0)}s")
    a = b
    for q in pos:                                             # blend neighbours only when a slow or fractional position asks for it
        while cur < int(q) + 1: nxt()
        f = q - int(q); yield a if f < .02 or s.get('blend', True) is False else b if f > .98 else cv2.addWeighted(a, 1 - f, b, f, 0)


def clouded(s, W, H, fps):
    """The shot with its first/last frames coming out of or going into a cloud."""
    a, b, n = s.get('cloud_in', 0), s.get('cloud_out', 0), s['frames']
    if not a and not b: yield from shot(s, W, H, fps); return
    from .fog import Cloud, sink
    c = Cloud(W, H); buf = []
    for m, f in enumerate(shot(s, W, H, fps)):
        if m < a or m >= n - b: buf.append(np.array(f))
        else: yield f
        if m == a - 1: yield from sink(buf, c, False); buf = []
    if buf: yield from sink(buf, c)


def cut(j, out, audio=None, master=False, scale=1.0):
    W, H = (int(x * scale) // 2 * 2 for x in j.get('size', [1920, 1080])); fps = j.get('fps', 60); w = Writer(out, W, H, fps, audio, master, j.get('mbps', 20)); tail = []
    for i, s in enumerate(j['shots']):
        nj = j['shots'][i + 1].get('join', 0) if i + 1 < len(j['shots']) else 0; buf = []; k = s.get('join', 0)
        for m, f in enumerate(clouded(s, W, H, fps)):
            if m < k: u = (m + 1) / (k + 1); f = cv2.addWeighted(tail[m], 1 - u, f, u, 0)
            if m >= s['frames'] - nj: buf.append(f.copy())
            else: w(f)
        tail = buf
    w.close(); print(f'{w.n} frames, {w.n / fps:.3f}s -> {out}'); return w.n


if __name__ == '__main__':
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); a.add_argument('spec'); a.add_argument('--out', default='cut.mp4'); a.add_argument('--audio'); a.add_argument('--master', action='store_true'); a.add_argument('--scale', type=float, default=1); o = a.parse_args(); cut(json.load(open(o.spec)), o.out, o.audio, o.master, o.scale)
