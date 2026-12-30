"""Frozen world: time stops on one frame and the camera flies through it.

  python -m studio.freeze src.mp4 --at 31.2 --move push|orbit|rise|pull --amount .4 --frames 90 --out freeze.mp4
  python -m studio.freeze still.png ...            (a still works too)
Depth comes from Depth Anything V2 Small; what the camera uncovers is filled from the background.
Keep moves short: up to about .5 holds together, further on the player and the minimap leave a smear behind them.
The lens narrows by itself so that the edge of the picture never shows. Always look at the last frame.
"""
import argparse, math, os, time
import cv2, numpy as np
from numba import njit, prange
from . import HOME
from .video import Writer, frames

_S = {}


def session(name):
    import onnxruntime as ort
    if name not in _S: o = ort.SessionOptions(); o.log_severity_level = 3; _S[name] = ort.InferenceSession(f'{HOME}/models/{name}.onnx', o, providers=['CPUExecutionProvider'])
    return _S[name]


def depth(im, side=644):
    """Relative inverse depth, 1 = nearest, edges snapped to the picture."""
    H, W = im.shape[:2]; h, w = side // 14 * 14, int(side * W / H) // 14 * 14; x = cv2.resize(im, (w, h), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
    x = ((x - (.485, .456, .406)) / (.229, .224, .225)).transpose(2, 0, 1)[None].astype(np.float32); s = session('depth'); d = s.run(None, {s.get_inputs()[0].name: x})[0][0]
    lo, hi = np.percentile(d, [.5, 99.5]); d = np.clip((d - lo) / max(hi - lo, 1e-6), 0, 1); d = cv2.resize(d, (W, H), interpolation=cv2.INTER_CUBIC)
    g = cv2.cvtColor(im, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255; r, e = 12, 4e-4; b = lambda a: cv2.boxFilter(a, -1, (r, r)); mg, md = b(g), b(d); A = (b(g * d) - mg * md) / (b(g * g) - mg * mg + e); f = b(A) * g + b(md - A * mg)   # guided filter
    return np.clip(.35 * d + .65 * f, 0, 1).astype(np.float32)


def background(im, d):
    """Second layer: the scene with near objects peeled off, for the areas a move uncovers."""
    H, W = d.shape; s = 4; dm = cv2.resize(d, (W // s, H // s), interpolation=cv2.INTER_AREA); far = cv2.erode(dm, np.ones((31, 31), np.uint8)); far = cv2.GaussianBlur(far, (0, 0), 7); m = ((dm - far) > .07).astype(np.uint8); m = cv2.dilate(m, np.ones((5, 5), np.uint8))
    sm = cv2.resize(im, (W // s, H // s), interpolation=cv2.INTER_AREA); fill = cv2.inpaint(sm, m, 5, cv2.INPAINT_TELEA); fd = cv2.inpaint((dm * 255).astype(np.uint8), m, 5, cv2.INPAINT_TELEA).astype(np.float32) / 255
    M = cv2.GaussianBlur(cv2.resize(m.astype(np.float32), (W, H)), (0, 0), 3)[..., None]; up = lambda a: cv2.resize(a, (W, H), interpolation=cv2.INTER_CUBIC); return (im * (1 - M) + up(fill).astype(np.float32) * M).clip(0, 255).astype(np.uint8), np.clip(d * (1 - M[..., 0]) + np.minimum(up(fd), d) * M[..., 0], 0, 1).astype(np.float32)


@njit(fastmath=True, inline='always')
def _s1(a, x, y, W, H):
    x = min(max(x, 0.0), W - 1.001); y = min(max(y, 0.0), H - 1.001); i, j = int(y), int(x); fy, fx = y - i, x - j; return (a[i, j] * (1 - fx) + a[i, j + 1] * fx) * (1 - fy) + (a[i + 1, j] * (1 - fx) + a[i + 1, j + 1] * fx) * fy


@njit(fastmath=True, inline='always')
def _at(D, w, C, dx, dy, dz, f, W, H, wn, wf):
    s = (1 / w - C[2]) / dz; u = (C[0] + dx * s) * w * f + W * .5 - .5; v = (C[1] + dy * s) * w * f + H * .5 - .5; return u, v, wf + (wn - wf) * _s1(D, u, v, W, H) - w


@njit(parallel=True, fastmath=True, cache=True)
def _warp(out, miss, im, d, bi, bd, f, fo, C, R, wn, wf):
    """Ray-march the depth map from the new camera; `miss` marks pixels that look past the edge of the picture."""
    h, w_ = miss.shape; H, W = d.shape; N = 56; q0 = W / w_
    for r in prange(h):
        for c in range(w_):
            a, b = ((c + .5) * q0 - W * .5) / fo, ((r + .5) * q0 - H * .5) / fo; dx = R[0, 0] * a + R[0, 1] * b + R[0, 2]; dy = R[1, 0] * a + R[1, 1] * b + R[1, 2]; dz = R[2, 0] * a + R[2, 1] * b + R[2, 2]
            w0 = min(wn, .98 / max(C[2], 1e-3)) if C[2] > 0 else wn; left = 1.0; out[r, c] = 0; miss[r, c] = 0
            for layer in range(2):
                D = d if layer == 0 else bd; I = im if layer == 0 else bi; wp = w0; pu, pv, pg = _at(D, w0, C, dx, dy, dz, f, W, H, wn, wf)
                if pg < 0:
                    for k in range(1, N + 1):
                        w = w0 + (wf - w0) * k / N; u, v, g = _at(D, w, C, dx, dy, dz, f, W, H, wn, wf)
                        if g >= 0:
                            for _ in range(6):                         # close in on the surface
                                m = .5 * (wp + w); um, vm, gm = _at(D, m, C, dx, dy, dz, f, W, H, wn, wf)
                                if gm >= 0: w, u, v, g = m, um, vm, gm
                                else: wp, pu, pv, pg = m, um, vm, gm
                            break
                        wp, pu, pv, pg = w, u, v, g
                    pu, pv = u, v
                part = left
                if layer == 0:                                       # a steep step in depth is the side of an object: look behind it
                    st = abs(_s1(D, pu + 3, pv, W, H) - _s1(D, pu - 3, pv, W, H)) + abs(_s1(D, pu, pv + 3, W, H) - _s1(D, pu, pv - 3, W, H)); st = min(max((st - .05) / .07, 0.0), 1.0); part = 1 - st * st * (3 - 2 * st)
                if part > 0:
                    if pu < -1 or pv < -1 or pu > W or pv > H: miss[r, c] = 1
                    for q in range(3): out[r, c, q] += part * _s1(I[:, :, q], pu, pv, W, H)
                left -= part
                if left < .004: break


MOVES = {  # end pose: right, down, forward, yaw, pitch
    'push': (0, 0, .42, 0, 0), 'orbit': (.34, -.03, .16, -9, 0), 'orbit-left': (-.34, -.03, .16, 9, 0), 'rise': (0, -.30, .05, 0, -9), 'pull': (0, -.12, -.40, 0, -3)}


def pose(m, k):
    x, y, z, yaw, pit = (v * k for v in m); a, b = math.radians(yaw), math.radians(pit); Ry = np.array([[math.cos(a), 0, math.sin(a)], [0, 1, 0], [-math.sin(a), 0, math.cos(a)]]); Rx = np.array([[1, 0, 0], [0, math.cos(b), -math.sin(b)], [0, math.sin(b), math.cos(b)]]); return np.array([x, y, z], np.float32), (Ry @ Rx).astype(np.float32)


class Freeze:
    def __init__(s, im, fov=80, wn=1.0, wf=.06): s.im = im; s.d = depth(im); s.bi, s.bd = background(im, s.d); s.f = im.shape[1] / 2 / math.tan(math.radians(fov) / 2); s.wn, s.wf = wn, wf; s.a, s.b = s.im.astype(np.float32), s.bi.astype(np.float32); s.zoom = 0.
    def look(s, m, k, z=0., small=1):
        H, W = s.d.shape; o = np.empty((H // small, W // small, 3), np.float32); e = np.empty(o.shape[:2], np.uint8); C, R = pose(m, k); _warp(o, e, s.a, s.d, s.b, s.bd, np.float32(s.f), np.float32(s.f * (1 + z * k)), C, R, np.float32(s.wn), np.float32(s.wf)); return o, e
    def settle(s, m, k):
        """Narrow the lens just enough that the move never shows what is outside the picture."""
        for z in np.arange(0, .42, .02):
            s.zoom = z / max(k, 1e-6)
            if max(s.look(m, k * u, s.zoom, 8)[1].mean() for u in (.5, 1)) < .002: break
        return z
    def frame(s, m, k): return s.look(m, k, s.zoom)[0]


def run(src, at, move, amount, n, out, size=(1920, 1080)):
    im = cv2.resize(cv2.imread(src)[..., ::-1], size, interpolation=cv2.INTER_AREA) if src.lower().endswith(('.png', '.jpg', '.jpeg')) else next(frames(src, *size, at, 1)).copy(); t = time.time(); z = Freeze(im); w = Writer(out, *size); m = MOVES[move]; lens = z.settle(m, amount)
    ease = lambda u: 1 - (1 - min(max(u, 0), 1)) ** 2.6                                    # starts at full speed, on the hit, then settles
    px = z.f * (abs(m[0]) + abs(m[1]) + .5 * abs(m[2]) + math.radians(abs(m[3]) + abs(m[4])))  # how far the nearest things travel over the whole move
    for i in range(n):
        a, b = (amount * ease((i + q) / max(n - 1, 1)) for q in (0, .5)); sub = min(max(int((b - a) * px / 2.5) + 1, 1), 8)  # enough sub-frames to blur, never to double
        w(sum(z.frame(m, a + (b - a) * j / sub) for j in range(sub)) / sub)
    w.close(); print(f'{n} frames in {time.time() - t:.0f}s, lens narrows by {lens:.0%} -> {out}')


if __name__ == '__main__':
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); a.add_argument('src'); a.add_argument('--at', type=float, default=0); a.add_argument('--move', choices=MOVES, default='orbit'); a.add_argument('--amount', type=float, default=.4); a.add_argument('--frames', type=int, default=90); a.add_argument('--out', default='freeze.mp4'); o = a.parse_args(); run(o.src, o.at, o.move, o.amount, o.frames, o.out)
