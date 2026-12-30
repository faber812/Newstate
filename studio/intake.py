"""Bring a recording in and make it easy to work with.

  python -m studio.intake "<Google Drive link | https link | file>" --name leck2
Writes projects/<name>/: src.* (untouched original), info.json, sheet_*.jpg (a frame a second, with timecodes).
A Drive file must be open to "anyone with the link"; files over 10 MB do not come through the Drive connector.
"""
import argparse, json, os, re, shutil, subprocess, sys
import cv2, numpy as np
from .video import frames, probe


def fetch(src, d):
    if os.path.exists(src): out = f'{d}/src{os.path.splitext(src)[1].lower()}'; os.path.abspath(src) == os.path.abspath(out) or shutil.copyfile(src, out); return out
    m = re.search(r'(?:/d/|[?&]id=)([\w-]{20,})', src) if 'google.com' in src else None; out = f'{d}/src.mp4'
    url = f'https://drive.usercontent.google.com/download?id={m[1]}&export=download&confirm=t' if m else src
    r = subprocess.run(['curl', '-sSL', '--fail', '--retry', '3', '-o', out + '.part', url], capture_output=True, text=True)
    if r.returncode: sys.exit(f'download failed: {r.stderr.strip()}')
    if open(out + '.part', 'rb').read(512).lstrip()[:1] == b'<': os.remove(out + '.part'); sys.exit('Drive returned a web page, not a video: open the file to "anyone with the link"')
    os.replace(out + '.part', out); return out


def sheets(p, d, dur, step=1.0, per=48, w=380, size=(1920, 1080)):
    h = int(w * size[1] / size[0]); T = []; out = []
    def flush():
        T.extend([np.zeros_like(T[0])] * (-len(T) % 6)); o = f'{d}/sheet_{len(out) + 1}.jpg'; cv2.imwrite(o, np.vstack([np.hstack(T[r:r + 6]) for r in range(0, len(T), 6)])[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 84]); out.append(o); T.clear()
    for i, f in enumerate(frames(p, w, h, fps=1 / step)):
        f = f.copy(); s = f'{(i + .5) * step:.1f}'; cv2.putText(f, s, (6, h - 8), 0, .62, (0, 0, 0), 4); cv2.putText(f, s, (6, h - 8), 0, .62, (255, 255, 0), 1); T.append(f)
        if len(T) == per: flush()
    if T: flush()
    return out


if __name__ == '__main__':
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); a.add_argument('src'); a.add_argument('--name', required=True); a.add_argument('--step', type=float, default=1.0); o = a.parse_args()
    d = f'projects/{o.name}'; os.makedirs(d, exist_ok=True); p = fetch(o.src, d); i = probe(p); json.dump(i, open(f'{d}/info.json', 'w'), indent=1); s = sheets(p, d, i['dur'], o.step)
    print(f"{p}: {i['w']}x{i['h']} {i['fps']:.2f} fps, {i['dur']:.1f}s, {i['codec']} {i['mbps']:.1f} Mbit/s, sound {'yes' if i['audio'] else 'NO'}\nsheets: {' '.join(s)}")
    if abs(i['w'] / i['h'] - 16 / 9) > .01: print(f"stretched to 16:9 it grows {i['w'] / i['h'] / (16 / 9):.2f}x in height")
