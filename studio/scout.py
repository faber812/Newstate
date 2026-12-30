"""Find the fights in a recording: every own kill, where its scene starts and ends, how bright it is.

  python -m studio.scout projects/x/src.mp4 [--out projects/x/fights.json] [--feed .08,.38,.34,.50]
NEW STATE writes your own kills in teal in the feed on the left; --feed is that box as shares of the frame (x0,y0,x1,y1).
Also writes fights.jpg: a row per kill, from 1.6 s before to 1.2 s after. Look at it before choosing: a teal wall can fool the
detector, and the feed line shows up about 0.1 s after the hit.
"""
import argparse, json, os
import cv2, numpy as np
from .video import frames, probe
FPS = 15


def scan(p, feed):
    W, H = 640, 360; x0, y0, x1, y1 = (int(round(v * s)) for v, s in zip(feed, (W, H, W, H))); teal, lum, dif, sharp, last = [], [], [], [], None
    for f in frames(p, W, H, fps=FPS):
        r, g, b = (f[y0:y1, x0:x1, k].astype(np.int16) for k in range(3)); teal.append(int(((g > 125) & (b > 85) & (g - r > 55) & (b - r > 20) & (g >= b - 10)).sum())); s = cv2.resize(f, (96, 54), interpolation=cv2.INTER_AREA); lum.append(float(s.mean())); q = cv2.cvtColor(f, cv2.COLOR_RGB2GRAY); sharp.append(float(cv2.Laplacian(q, cv2.CV_32F).var())); s = s.astype(np.int16); dif.append(0. if last is None else float(np.abs(s - last).mean())); last = s
    return [np.array(v, float) for v in (teal, lum, dif, sharp)]


def cuts(dif, sharp):
    """Hard cuts and zoom-blur transitions of an already edited clip."""
    med = np.array([np.median(dif[max(i - 12, 0):i + 13]) for i in range(len(dif))]); k = np.where((dif > 24) & (dif > 2.2 * med))[0]; out = []
    for i in k:
        if out and i - out[-1] < .35 * FPS: continue
        out.append(int(i))
    return [i / FPS for i in out]


def fights(p, feed):
    teal, lum, dif, sharp = scan(p, feed); n = len(teal); on = teal > max(70, .30 * np.percentile(teal, 98)); c = cuts(dif, sharp); K = []
    for i in range(1, n):
        if on[i] and not on[max(i - 3, 0):i].any() and on[i:i + 5].mean() > .75:
            t = (i - 2) / FPS; a = max([x for x in c if x < t - .15] + [0.]); b = min([x for x in c if x > t + .15] + [n / FPS]); K.append({'kill': round(t, 2), 'scene': [round(a, 2), round(b, 2)], 'before': round(t - a, 2), 'after': round(b - t, 2), 'bright': round(float(lum[int(a * FPS):int(b * FPS) + 1].mean())), 'dark': bool(np.percentile(lum[int(a * FPS):int(b * FPS) + 1], 50) < 70)})
    return K, c


def sheet(p, K, out, w=320):
    T = []; h = w * 9 // 16
    for k in K:
        for d in (-1.6, -.8, -.25, .1, .6, 1.2):
            f = next(frames(p, w, h, max(k['kill'] + d, 0), 1), None); f = np.zeros((h, w, 3), np.uint8) if f is None else f.copy(); s = f"{k['kill'] + d:.2f}"; cv2.putText(f, s, (5, h - 7), 0, .5, (0, 0, 0), 3); cv2.putText(f, s, (5, h - 7), 0, .5, (255, 255, 0) if d < 0 else (90, 255, 120), 1); T.append(f)
    if T: cv2.imwrite(out, np.vstack([np.hstack(T[r:r + 6]) for r in range(0, len(T), 6)])[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 86])


if __name__ == '__main__':
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); a.add_argument('src'); a.add_argument('--out'); a.add_argument('--feed', default='.08,.38,.34,.50'); o = a.parse_args(); out = o.out or os.path.join(os.path.dirname(o.src), 'fights.json')
    K, c = fights(o.src, [float(v) for v in o.feed.split(',')]); json.dump({'src': o.src, 'length': probe(o.src)['dur'], 'fights': K, 'cuts': [round(x, 2) for x in c]}, open(out, 'w'), indent=1); sheet(o.src, K, os.path.splitext(out)[0] + '.jpg')
    for k in K: print(f"kill {k['kill']:6.2f}  scene {k['scene'][0]:.2f}-{k['scene'][1]:.2f}  {k['before']:.1f}s before, {k['after']:.1f}s after, brightness {k['bright']}{'  DARK' if k['dark'] else ''}")
    print(f'{len(K)} kills, {len(c)} cuts -> {out}')
