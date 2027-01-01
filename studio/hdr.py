"""Phone recordings are often HDR (HLG, BT.2020). Read as they are, they come out grey and dim: whites at 225, pale colours.
`vf(path)` gives the ffmpeg filter that turns such a recording into a normal BT.709 picture, '' when the file is not HDR. studio.video.frames applies it by itself.

  python -m studio.hdr clip.mp4          says what the file is and writes hdr_look.jpg: left as stored, right as it should look
"""
import json, os, subprocess, sys
import numpy as np

CUBE = os.path.expanduser('~/.studio/hlg_sdr.cube')


def hlg_to_sdr(s):
    """HLG signal (n,3) 0..1 -> BT.709 signal for a 2.4 display; the reference white (HLG .75) lands at 235, brighter things roll off softly and keep their drawing"""
    a, b, c = .17883277, .28466892, .55991073; e = np.where(s <= .5, s * s / 3, (np.exp((s - c) / a) + b) / 12); y = e @ [.2627, .6780, .0593]; f = e * (1000 / 203.) * np.maximum(y, 1e-9)[:, None] ** .2
    l = np.maximum(f @ np.array([[1.660491, -.587641, -.072850], [-.124550, 1.132900, -.008349], [-.018151, -.100579, 1.118730]]).T, 0); k = lambda x: np.where(x < .5, x, .5 + .5 * (1 - np.exp(-(np.maximum(x, .5) - .5) / .56))); m = np.maximum(l.max(1, keepdims=True), 1e-6)
    return np.clip(.5 * l * k(m) / m + .5 * k(l), 0, 1) ** (1 / 2.4)


def cube(p=CUBE, n=65):
    if not os.path.exists(p):
        os.makedirs(os.path.dirname(p), exist_ok=True); g = np.linspace(0, 1, n); b, gr, r = np.meshgrid(g, g, g, indexing='ij'); o = hlg_to_sdr(np.stack([r, gr, b], -1).reshape(-1, 3)); t = f'{p}.{os.getpid()}'
        open(t, 'w').write(f'LUT_3D_SIZE {n}\n' + '\n'.join('%.6f %.6f %.6f' % tuple(v) for v in o) + '\n'); os.replace(t, p)
    return p


_seen = {}


def transfer(p):
    if p not in _seen:
        r = subprocess.run(['ffprobe', '-v', 'error', '-select_streams', 'v:0', '-show_entries', 'stream=color_transfer', '-of', 'json', p], capture_output=True, text=True); s = json.loads(r.stdout or '{}').get('streams') or [{}]; _seen[p] = s[0].get('color_transfer', '')
    return _seen[p]


def vf(p):
    t = transfer(p)
    if t == 'smpte2084': sys.stderr.write(f'{p} is HDR10 (PQ): only HLG is converted here, check the brightness by eye\n')
    return f'scale=in_color_matrix=bt2020:in_range=tv:out_range=pc:flags=lanczos+accurate_rnd,format=gbrp16le,lut3d={cube()}:interp=tetrahedral' if t == 'arib-std-b67' else ''


if __name__ == '__main__':
    if len(sys.argv) < 2 or sys.argv[1] in ('-h', '--help'): sys.exit(__doc__)
    import cv2
    from .video import frames, probe
    p = sys.argv[1]; d = probe(p)['dur']; f = vf(p); print(p, 'is', 'HDR (HLG): it gets converted' if f else f'normal video ({transfer(p) or "no transfer named"})'); R = []
    for t in np.linspace(d * .1, d * .9, 5): a, b = (next(frames(p, 800, 450, t, 1, hdr=h)) for h in (False, True)); R.append(np.hstack([a, b])); print('%.1f s: mean %.0f -> %.0f, whites %.0f -> %.0f' % (t, a.mean(), b.mean(), np.percentile(a, 99.5), np.percentile(b, 99.5)))
    cv2.imwrite('hdr_look.jpg' if len(sys.argv) < 3 else sys.argv[2], np.vstack(R)[..., ::-1], [1, 88])
