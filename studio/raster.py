"""Small CPU renderer for real 3D things inside gameplay: fields of flowers, grass, flying petals, meshes, letters.

Everything is triangles in the world of a tracked game camera. A frame is the mean of several moments inside the
exposure (motion blur and smooth edges in one go), tested against the depth of the game picture, with sun shadows.
World: x right, y forward, z up, metres. Camera: C (position), R (world to camera, rows right/down/forward), fx, fy, cx, cy.
"""
import math
import numpy as np
from numba import njit, prange


@njit(parallel=True, fastmath=True, cache=True)
def place(tv, tn, tc, ti, pos, yaw, tilt, tdir, scale, grow, tint, sway, out_v, out_n, out_c):
    """Instances of one template. tv: verts, tn: normals, tc: rgb + bend weight, ti: triangles.
    grow: per instance (height 0..1, open 0..1); template verts carry closed pose in tv[:,3:6]."""
    N = pos.shape[0]; T = ti.shape[0]
    for i in prange(N):
        s = scale[i]; g = grow[i, 0]; o = grow[i, 1]
        if g <= 0.001:
            for t in range(T):
                for k in range(3): out_v[i * T + t, k, 2] = -1e9
            continue
        cy, sy = math.cos(yaw[i]), math.sin(yaw[i]); ct, st = math.cos(tilt[i]), math.sin(tilt[i]); dx, dy = math.cos(tdir[i]), math.sin(tdir[i])
        for t in range(T):
            for k in range(3):
                j = ti[t, k]
                x = tv[j, 0] * o + tv[j, 3] * (1 - o); y = tv[j, 1] * o + tv[j, 4] * (1 - o); z = tv[j, 2] * o + tv[j, 5] * (1 - o)
                x, y = x * cy - y * sy, x * sy + y * cy
                w = tc[j, 3]; b = (st + sway[i]) * w * w
                x += dx * b; y += dy * b; z *= (0.25 + 0.75 * ct) if w > 0 else 1.0
                e = 0.35 + 0.65 * g
                out_v[i * T + t, k, 0] = pos[i, 0] + x * s * e; out_v[i * T + t, k, 1] = pos[i, 1] + y * s * e; out_v[i * T + t, k, 2] = pos[i, 2] + z * s * g
                nx, ny, nz = tn[j, 0], tn[j, 1], tn[j, 2]; nx, ny = nx * cy - ny * sy, nx * sy + ny * cy
                out_n[i * T + t, k, 0] = nx; out_n[i * T + t, k, 1] = ny; out_n[i * T + t, k, 2] = nz
                q, m = tc[j, 4], tc[j, 5]                                        # share of the plant's own colour here; outer or inner one
                for c in range(3): out_c[i * T + t, k, c] = tc[j, c] * ((1 - q) + q * (tint[i, c] * (1 - m) + tint[i, 3 + c] * m))


@njit(parallel=True, fastmath=True, cache=True)
def shade(v, n, c, sun, sun_rgb, sky_rgb, gnd_rgb, eye, back, out):
    """Two sided wrap lighting with light shining through thin leaves."""
    for t in prange(v.shape[0]):
        for k in range(3):
            nx, ny, nz = n[t, k, 0], n[t, k, 1], n[t, k, 2]; l = math.sqrt(nx * nx + ny * ny + nz * nz) + 1e-9; nx /= l; ny /= l; nz /= l
            if (eye[0] - v[t, k, 0]) * nx + (eye[1] - v[t, k, 1]) * ny + (eye[2] - v[t, k, 2]) * nz < 0: nx, ny, nz = -nx, -ny, -nz
            d = nx * sun[0] + ny * sun[1] + nz * sun[2]; lit = max(d * .8 + .2, 0.0) if d > -.25 else 0.0
            if d < 0: lit = max(lit, -d * back)
            a = .5 + .5 * nz
            for j in range(3): out[t, k, j] = c[t, k, j] * (sky_rgb[j] * a + gnd_rgb[j] * (1 - a)); out[t, k, 3 + j] = c[t, k, j] * sun_rgb[j] * lit


@njit(parallel=True, fastmath=True, cache=True)
def project(v, C, R, fx, fy, cx, cy, out):
    for t in prange(v.shape[0]):
        ok = True
        for k in range(3):
            x, y, z = v[t, k, 0] - C[0], v[t, k, 1] - C[1], v[t, k, 2] - C[2]
            zc = R[2, 0] * x + R[2, 1] * y + R[2, 2] * z
            if v[t, k, 2] < -1e8 or zc < .06: ok = False; break
            out[t, k, 0] = cx + fx * (R[0, 0] * x + R[0, 1] * y + R[0, 2] * z) / zc; out[t, k, 1] = cy + fy * (R[1, 0] * x + R[1, 1] * y + R[1, 2] * z) / zc; out[t, k, 2] = 1 / zc
        if not ok: out[t, 0, 2] = 0


@njit(parallel=True, fastmath=True, cache=True)
def sun_depth(v, S, U, V, c0, half, n, buf):
    """Orthographic depth map seen from the sun: buf holds the largest distance towards the sun."""
    k0 = n / (2 * half); bands = 16; h = n // bands
    for b in prange(bands):
        y0, y1 = b * h, (b + 1) * h
        buf[y0:y1] = -1e9
        for t in range(v.shape[0]):
            if v[t, 0, 2] < -1e8: continue
            ay = ((v[t, 0, 0] - c0[0]) * V[0] + (v[t, 0, 1] - c0[1]) * V[1] + (v[t, 0, 2] - c0[2]) * V[2]) * k0 + n / 2
            if ay < y0 - 60 or ay > y1 + 60: continue
            by = ((v[t, 1, 0] - c0[0]) * V[0] + (v[t, 1, 1] - c0[1]) * V[1] + (v[t, 1, 2] - c0[2]) * V[2]) * k0 + n / 2
            cy = ((v[t, 2, 0] - c0[0]) * V[0] + (v[t, 2, 1] - c0[1]) * V[1] + (v[t, 2, 2] - c0[2]) * V[2]) * k0 + n / 2
            lo, hi = min(ay, by, cy), max(ay, by, cy)
            if hi < y0 or lo >= y1: continue
            ax = ((v[t, 0, 0] - c0[0]) * U[0] + (v[t, 0, 1] - c0[1]) * U[1] + (v[t, 0, 2] - c0[2]) * U[2]) * k0 + n / 2
            bx = ((v[t, 1, 0] - c0[0]) * U[0] + (v[t, 1, 1] - c0[1]) * U[1] + (v[t, 1, 2] - c0[2]) * U[2]) * k0 + n / 2
            cx = ((v[t, 2, 0] - c0[0]) * U[0] + (v[t, 2, 1] - c0[1]) * U[1] + (v[t, 2, 2] - c0[2]) * U[2]) * k0 + n / 2
            x0, x1 = int(max(min(ax, bx, cx), 0)), int(min(max(ax, bx, cx) + 1, n - 1)); r0, r1 = int(max(lo, y0)), int(min(hi + 1, y1 - 1))
            if x1 - x0 > 200: continue
            d = ((v[t, 0, 0] + v[t, 1, 0] + v[t, 2, 0]) * S[0] + (v[t, 0, 1] + v[t, 1, 1] + v[t, 2, 1]) * S[1] + (v[t, 0, 2] + v[t, 1, 2] + v[t, 2, 2]) * S[2]) / 3
            ar = (bx - ax) * (cy - ay) - (cx - ax) * (by - ay)
            if abs(ar) < 1e-6: continue
            q = 1 / ar
            for r in range(r0, r1 + 1):
                for x in range(x0, x1 + 1):
                    px, py = x + .5, r + .5
                    w1 = ((px - ax) * (cy - ay) - (cx - ax) * (py - ay)) * q; w2 = ((bx - ax) * (py - ay) - (px - ax) * (by - ay)) * q
                    if w1 >= -.02 and w2 >= -.02 and w1 + w2 <= 1.02 and d > buf[r, x]: buf[r, x] = d


@njit(fastmath=True, inline='always')
def _lit(buf, n, k0, c0, S, U, V, x, y, z, bias):
    u = ((x - c0[0]) * U[0] + (y - c0[1]) * U[1] + (z - c0[2]) * U[2]) * k0 + n / 2; w = ((x - c0[0]) * V[0] + (y - c0[1]) * V[1] + (z - c0[2]) * V[2]) * k0 + n / 2
    if u < 2 or w < 2 or u > n - 3 or w > n - 3: return 1.0
    d = x * S[0] + y * S[1] + z * S[2] + bias; a = 0.0; i, j = int(w), int(u)
    for di in range(-1, 2):
        for dj in range(-1, 2): a += 1.0 if buf[i + di, j + dj] < d else 0.0
    return a / 9


@njit(parallel=True, fastmath=True, cache=True)
def shadows(v, sh, buf, n, half, c0, S, U, V, bias, keep):
    """Multiplies the sun part of every vertex by the shadow map and adds it to the sky part."""
    k0 = n / (2 * half)
    for t in prange(v.shape[0]):
        if v[t, 0, 2] < -1e8: continue
        for k in range(3):
            l = keep + (1 - keep) * _lit(buf, n, k0, c0, S, U, V, v[t, k, 0], v[t, k, 1], v[t, k, 2], bias)
            for j in range(3): sh[t, k, j] += sh[t, k, 3 + j] * l


@njit(parallel=True, fastmath=True, cache=True)
def draw(p, sh, W, H, jx, jy, zs, soft, col, cov, zb, bright):
    """One moment: z-tested triangles, tested against the inverse depth of the game picture zs (0 = far)."""
    bands = 24; h = (H + bands - 1) // bands
    for b in prange(bands):
        y0, y1 = b * h, min((b + 1) * h, H)
        zb[y0:y1] = 0
        for t in range(p.shape[0]):
            if p[t, 0, 2] <= 0: continue
            ay, by, cy = p[t, 0, 1] + jy, p[t, 1, 1] + jy, p[t, 2, 1] + jy
            lo, hi = min(ay, by, cy), max(ay, by, cy)
            if hi < y0 or lo >= y1: continue
            ax, bx, cx = p[t, 0, 0] + jx, p[t, 1, 0] + jx, p[t, 2, 0] + jx; xl, xh = min(ax, bx, cx), max(ax, bx, cx)
            if xh < 0 or xl >= W: continue
            ar = (bx - ax) * (cy - ay) - (cx - ax) * (by - ay)
            if abs(ar) < 1e-7: continue
            q = 1 / ar; r0, r1 = int(max(math.ceil(lo - .5), y0)), int(min(math.floor(hi - .5), y1 - 1)); x0, x1 = int(max(math.ceil(xl - .5), 0)), int(min(math.floor(xh - .5), W - 1))
            za, zb_, zc = p[t, 0, 2], p[t, 1, 2], p[t, 2, 2]
            for r in range(r0, r1 + 1):
                py = r + .5
                for x in range(x0, x1 + 1):
                    px = x + .5; w1 = ((px - ax) * (cy - ay) - (cx - ax) * (py - ay)) * q
                    if w1 < 0: continue
                    w2 = ((bx - ax) * (py - ay) - (px - ax) * (by - ay)) * q
                    if w2 < 0 or w1 + w2 > 1: continue
                    w0 = 1 - w1 - w2; z = za * w0 + zb_ * w1 + zc * w2
                    if z <= zb[r, x] or z * soft < zs[r, x]: continue
                    zb[r, x] = z; bright[r, x, 0] = sh[t, 0, 0] * w0 + sh[t, 1, 0] * w1 + sh[t, 2, 0] * w2; bright[r, x, 1] = sh[t, 0, 1] * w0 + sh[t, 1, 1] * w1 + sh[t, 2, 1] * w2; bright[r, x, 2] = sh[t, 0, 2] * w0 + sh[t, 1, 2] * w1 + sh[t, 2, 2] * w2
        for r in range(y0, y1):
            for x in range(W):
                if zb[r, x] > 0:
                    cov[r, x] += 1; col[r, x, 0] += bright[r, x, 0]; col[r, x, 1] += bright[r, x, 1]; col[r, x, 2] += bright[r, x, 2]


@njit(parallel=True, fastmath=True, cache=True)
def ground_light(zs, C, R, fx, fy, cx, cy, buf, n, half, c0, S, U, V, bias, step, out):
    """Sunlight share left on the game's own surfaces after the new things throw their shadows (low resolution map)."""
    k0 = n / (2 * half); h, w = out.shape
    for r in prange(h):
        for q in range(w):
            y, x = min(int((r + .5) * step), zs.shape[0] - 1), min(int((q + .5) * step), zs.shape[1] - 1); iz = zs[y, x]
            if iz <= 0: out[r, q] = 1; continue
            z = 1 / iz; a, b = (x + .5 - cx) / fx * z, (y + .5 - cy) / fy * z
            out[r, q] = _lit(buf, n, k0, c0, S, U, V, C[0] + R[0, 0] * a + R[1, 0] * b + R[2, 0] * z, C[1] + R[0, 1] * a + R[1, 1] * b + R[2, 1] * z, C[2] + R[0, 2] * a + R[1, 2] * b + R[2, 2] * z, bias)


def lens(cam, K, aperture, focus, cam2=None):
    """K cameras spread over the aperture (metres) and, with cam2, over the move inside the exposure: soft foreground for free."""
    C, R, fx, fy, cx, cy = cam; o = []
    for k in range(K):
        r = aperture * math.sqrt((k * .618034 + .5) % 1); a = k * 2.399963; dx, dy = r * math.cos(a), r * math.sin(a); c, q = C, R
        if cam2 is not None: u = (k + .5) / K; c = C + (cam2[0] - C) * u; q = R + (cam2[1] - R) * u
        o.append((c + q[0] * dx + q[1] * dy, q, fx, fy, cx + fx * dx / focus, cy + fy * dy / focus))
    return o


def sun_frame(S):
    S = np.asarray(S, np.float32); S = S / np.linalg.norm(S); U = np.cross(S, [0, 0, 1.0]).astype(np.float32); U /= np.linalg.norm(U); return S, U, np.cross(S, U).astype(np.float32)


class Scene:
    """scene = Scene(1920, 1080); add(...) triangles; frame(camera function of the exposure moment, inverse depth)"""

    def __init__(s, W, H, sun=(.4, -.3, .8), sun_rgb=(2.1, 1.95, 1.7), sky_rgb=(.52, .60, .74), gnd_rgb=(.30, .28, .20), shadow=(2048, 16.0)):
        s.W, s.H = W, H; s.S, s.U, s.V = sun_frame(sun); s.sun_rgb, s.sky, s.gnd = (np.asarray(x, np.float32) for x in (sun_rgb, sky_rgb, gnd_rgb)); s.n, s.half = shadow; s.buf = np.full((s.n, s.n), -1e9, np.float32)
        s.col = np.zeros((H, W, 3), np.float32); s.cov = np.zeros((H, W), np.float32); s.zb = np.zeros((H, W), np.float32); s.br = np.zeros((H, W, 3), np.float32); s.c0 = np.zeros(3, np.float32)

    def light(s, v, n, c, eye, back=.55, bias=.02, keep=.0, cast=True):
        """v,n,c: triangles (T,3,3). Returns the lit colours; the shadow map stays for ground()."""
        sh = np.empty((v.shape[0], 3, 6), np.float32); shade(v, n, c, s.S, s.sun_rgb, s.sky, s.gnd, np.asarray(eye, np.float32), back, sh)
        if cast: sun_depth(v, s.S, s.U, s.V, s.c0, s.half, s.n, s.buf); shadows(v, sh, s.buf, s.n, s.half, s.c0, s.S, s.U, s.V, bias, keep)
        else: sh[..., :3] += sh[..., 3:]
        return sh

    def frame(s, parts, cams, zs, soft=1.03):
        """parts: list of (v, lit) or (v, lit, v_end) for things that move inside the exposure; cams: one camera per moment, (C, R, fx, fy, cx, cy).
        zs: inverse depth of the game picture, 0 where nothing hides. Returns premultiplied linear colour, coverage, inverse depth of the last moment."""
        s.col[:] = 0; s.cov[:] = 0; K = len(cams); sh = np.concatenate([q[1][..., :3] for q in parts]) if len(parts) > 1 else parts[0][1]; n = len(sh); p = np.empty((n, 3, 3), np.float32); g = [None if len(q) < 3 else q[2] - q[0] for q in parts]
        for k, (C, R, fx, fy, cx, cy) in enumerate(cams):
            i = 0
            for q, e in zip(parts, g): m = len(q[0]); project(q[0] if e is None else q[0] + e * ((k + .5) / K), np.asarray(C, np.float32), np.asarray(R, np.float32), fx, fy, cx, cy, p[i:i + m]); i += m
            a, b = (k * .754877 + .5) % 1 - .5, (k * .569840 + .5) % 1 - .5; draw(p, sh, s.W, s.H, a, b, zs, soft, s.col, s.cov, s.zb, s.br)
        return s.col / K, s.cov / K, s.zb

    def ground(s, zs, cam, step=2, bias=.05):
        C, R, fx, fy, cx, cy = cam; out = np.empty((s.H // step, s.W // step), np.float32)
        ground_light(zs, np.asarray(C, np.float32), np.asarray(R, np.float32), fx, fy, cx, cy, s.buf, s.n, s.half, s.c0, s.S, s.U, s.V, bias, step, out); return out
