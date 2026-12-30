"""Real-terrain island flights: the "one shot" scale move.

  python -m studio.world bake   --color map.png --height height16.png --out world_dir [--look gold]
  python -m studio.world render --world world_dir --path flight.json --out frames_dir|clip.mp4 [--start --end --scale]
  python -m studio.world still  --world world_dir --path flight.json --t 1.5 --out still.png

Sun, shadows and ambient occlusion are baked into the texture once, so a frame only pays for the
ray hit, clouds and haze. Distances are metres; x runs east, y runs north, the map centre is 0,0.
pitch -90 looks straight down, yaw 0 looks north, 90 east.
flight.json: {"fps":60,"size":[1920,1080],"clouds":0.3,
  "keys":[{"t":0,"x":0,"y":0,"alt":1500,"pitch":-30,"yaw":75,"fov":62[,"roll":0]},...],
  "puffs":[[x,y,radius,strength[,t0,t1,strength1]],...]  extra cloud banks to fly through (or to thin out over time); below 0 clears the sky
  "words":[{"text":"MYLTA","x":..,"y":..,"width":900,"yaw":75,"tall":1.8[,"font":"a.ttf"],
            "color":"#fff","color2":"#fff","in":0.5,"fade":0.3[,"out":2.0][,"z":220]},...]}
            letters lie on land or sea; with "z" they float level at that height, so hills don't bend them
"""
import argparse, json, math, os, subprocess, time
import cv2, numpy as np
from numba import njit, prange
from . import HOME

# sun azimuth/elevation; ground sun, ground sky, horizon at the sun, horizon away, zenith, cloud sun, cloud sky (linear)
LOOKS = {
    'gold': dict(sun=(300, 17), gs=(5.6, 3.72, 2.05), ga=(.62, .70, .92), hs=(1.42, .74, .32), hf=(.80, .64, .76), ze=(.20, .38, .76), cs=(1.12, .74, .44), ca=(.36, .39, .54)),
    'day': dict(sun=(305, 38), gs=(3.05, 2.62, 2.02), ga=(.42, .56, .82), hs=(.95, .90, .86), hf=(.66, .76, .98), ze=(.16, .33, .74), cs=(1.02, .95, .84), ca=(.50, .60, .78)),
}


DEEP = (.013, .062, .112)                                                       # open water


def sun_dir(az, el): a, e = math.radians(az), math.radians(el); return np.array([math.sin(a) * math.cos(e), math.cos(a) * math.cos(e), math.sin(e)], np.float32)


def look(k): s = sun_dir(*k['sun']); h = math.hypot(s[0], s[1]); return np.array([*s, s[0] / h, s[1] / h, *k['hs'], *k['hf'], *k['ze'], *k['cs'], *k['ca']], np.float32)


# ---------------------------------------------------------------- bake
@njit(parallel=True, fastmath=True, cache=True)
def _shadow(h, cell, sx, sy, slope):
    n = h.shape[0]; out = np.ones((n, n), np.float32)
    for r in prange(n):
        for c in range(n):
            z0 = h[r, c] + 1.0; lit = 1.0; d = 1.5
            while d < 420:
                rr, cc = r - sy * d, c + sx * d
                if rr < 0 or cc < 0 or rr >= n - 1 or cc >= n - 1: break
                gap = (z0 + slope * d * cell - h[int(rr), int(cc)]) / (d * cell)
                lit = min(lit, 0.5 + 9.0 * gap)
                if lit <= 0: lit = 0.0; break
                d *= 1.11 if d > 9 else 1.0; d += 0.9
            out[r, c] = lit
    return out


@njit(parallel=True, fastmath=True, cache=True)
def _ao(h, cell):
    n = h.shape[0]; out = np.empty((n, n), np.float32); K = 10
    for r in prange(n):
        for c in range(n):
            acc = 0.0
            for k in range(K):
                a = 2 * math.pi * (k + 0.5 * ((r + c) & 1)) / K; dx, dy = math.cos(a), math.sin(a); mx = 0.0; d = 1.5
                while d < 60:
                    rr, cc = r + dy * d, c + dx * d
                    if rr < 0 or cc < 0 or rr >= n - 1 or cc >= n - 1: break
                    s = (h[int(rr), int(cc)] - h[r, c]) / (d * cell)
                    if s > mx: mx = s
                    d *= 1.6
                acc += 1.0 - mx / math.sqrt(1 + mx * mx)
            out[r, c] = acc / K
    return out


def bake(color, height, out, size_m=8192.0, sea=32500.0, exaggerate=1.9, gain=1.0, kind='gold', sun=None):
    os.makedirs(out, exist_ok=True); t = time.time(); k = dict(LOOKS[kind]); k['sun'] = tuple(sun or k['sun']); S = sun_dir(*k['sun'])
    hr = cv2.imread(height, cv2.IMREAD_UNCHANGED).astype(np.float32)
    h = cv2.resize(hr, (2048, 2048), interpolation=cv2.INTER_AREA); h = (h - sea) / 128.0 * exaggerate
    h = np.where(h < 0, np.maximum(h * 0.2, -4), h).astype(np.float32); cell = size_m / 2048
    gy, gx = np.gradient(cv2.GaussianBlur(h, (0, 0), 0.6), cell); inv = 1 / np.sqrt(gx * gx + gy * gy + 1)
    ndl = np.clip((-gx * S[0] + gy * S[1] + S[2]) * inv, 0, None)
    hl = math.hypot(S[0], S[1]); sh = np.clip(_shadow(h, cell, S[0] / hl, S[1] / hl, S[2] / hl), 0, 1); ao = _ao(h, cell)
    col = cv2.imread(color)[..., ::-1]; n = col.shape[0]
    if n > 8192: col = cv2.resize(col, (8192, 8192), interpolation=cv2.INTER_AREA); n = 8192
    lin = (col.astype(np.float32) / 255.0) ** 2.0                                  # in-game maps are dark and already shaded:
    lum = lin.mean(-1, keepdims=True); lin = np.clip(lum + (lin - lum) * 1.30, 0, 1); lin = np.power(lin, 0.90) * 1.75 * gain; lin = lin / (1 + 0.35 * lin.max(-1, keepdims=True))
    water = cv2.resize((h <= 0.05).astype(np.float32), (n, n), interpolation=cv2.INTER_LINEAR)
    s4 = cv2.resize(col, (n // 4, n // 4), interpolation=cv2.INTER_AREA); med = cv2.medianBlur(s4, 11); sea4 = cv2.erode((h <= 0.05).astype(np.uint8), np.ones((3, 3), np.uint8)); sea4 = cv2.resize(sea4, (n // 4, n // 4), interpolation=cv2.INTER_NEAREST)
    odd = ((s4.astype(np.int16).max(-1) - med.astype(np.int16).max(-1)) > 14) & (sea4 > 0); num, lab, st, _ = cv2.connectedComponentsWithStats(odd.astype(np.uint8), connectivity=8); dot = np.zeros(num, bool); dot[1:] = (st[1:, 4] < 40) & (np.maximum(st[1:, 2], st[1:, 3]) < 9)
    dots = cv2.dilate(dot[lab].astype(np.uint8), np.ones((5, 5), np.uint8)); dots = cv2.resize(dots, (n, n), interpolation=cv2.INTER_NEAREST).astype(bool); med = cv2.resize(cv2.GaussianBlur(med, (0, 0), 2), (n, n), interpolation=cv2.INTER_LINEAR)[dots].astype(np.float32) / 255
    light = np.stack([ndl * sh * a + ao * inv * b for a, b in zip(k['gs'], k['ga'])], -1)
    light = cv2.resize(light.astype(np.float32), (n, n), interpolation=cv2.INTER_LINEAR)
    flat = np.array([1.36, 1.40, 1.44], np.float32)
    lin[dots] = np.power(np.clip(med ** 2, 0, 1), .9) * 1.75 * gain
    far = cv2.distanceTransform((h <= 0.05).astype(np.uint8), cv2.DIST_L2, 5) * cell; far = np.clip((far - 120) / 620, 0, 1); far = cv2.resize(cv2.GaussianBlur((far * far * (3 - 2 * far)).astype(np.float32), (0, 0), 4), (n, n), interpolation=cv2.INTER_LINEAR)[..., None]
    lit = lin * (light * (1 - water[..., None]) + flat * water[..., None]) * 0.72; lit = lit * (1 - far) + np.array(DEEP, np.float32) * far
    mips = [np.clip(np.sqrt(np.clip(lit, 0, 4) / 4) * 65535, 0, 65535).astype(np.uint16)]
    while mips[-1].shape[0] > 32: mips.append(cv2.resize(mips[-1], None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA))
    for i, m in enumerate(mips): np.save(f'{out}/mip{i}.npy', m)
    np.save(f'{out}/h.npy', h)
    rng = np.random.default_rng(7); N = 1024; acc = np.zeros((N, N), np.float32)   # tileable cloud noise
    f = np.hypot(*np.meshgrid(np.fft.fftfreq(N) * N, np.fft.fftfreq(N) * N))
    for lo, p in ((2.2, 1.72), (9, 1.45)):
        s = np.fft.fft2(rng.standard_normal((N, N))) * np.where(f < lo, 0, 1 / np.maximum(f, 1) ** p); x = np.fft.ifft2(s).real
        x = (x - x.mean()) / x.std(); acc = acc + x * 0.8 if lo < 5 else np.stack([acc, x.astype(np.float32)], -1)
    np.save(f'{out}/cloud.npy', acc.astype(np.float32))
    N = 96; q = np.fft.fftfreq(N) * N; f = np.sqrt(q[:, None, None] ** 2 + q[None, :, None] ** 2 + q[None, None, :] ** 2)
    x = np.fft.ifftn(np.fft.fftn(rng.standard_normal((N, N, N))) * np.where(f < 1.5, 0, 1 / np.maximum(f, 1) ** 2.25)).real; np.save(f'{out}/vol.npy', ((x - x.mean()) / x.std()).astype(np.float32))
    json.dump({'size_m': size_m, 'levels': len(mips), 'n': n, 'look': k}, open(f'{out}/world.json', 'w')); print(f'baked {n}px world, sun {k["sun"]}, in {time.time() - t:.0f}s -> {out}')


# ---------------------------------------------------------------- shading helpers
@njit(fastmath=True, inline='always')
def _bil(a, x, y, n):
    x = min(max(x, 0.0), n - 1.001); y = min(max(y, 0.0), n - 1.001); i, j = int(y), int(x); fy, fx = y - i, x - j
    return (a[i, j] * (1 - fx) + a[i, j + 1] * fx) * (1 - fy) + (a[i + 1, j] * (1 - fx) + a[i + 1, j + 1] * fx) * fy


@njit(fastmath=True, inline='always')
def _cl(cl, x, y, k):
    x -= math.floor(x); y -= math.floor(y); x *= 1024; y *= 1024; j, i = int(x), int(y); fx, fy = x - j, y - i; j &= 1023; i &= 1023; j1, i1 = (j + 1) & 1023, (i + 1) & 1023
    return (cl[i, j, k] * (1 - fx) + cl[i, j1, k] * fx) * (1 - fy) + (cl[i1, j, k] * (1 - fx) + cl[i1, j1, k] * fx) * fy


@njit(fastmath=True, inline='always')
def _v3(vol, x, y, z):
    x = (x - math.floor(x)) * 96; y = (y - math.floor(y)) * 96; z = (z - math.floor(z)) * 96; i, j, k = int(x), int(y), int(z); fx, fy, fz = x - i, y - j, z - k
    i %= 96; j %= 96; k %= 96; i1, j1, k1 = (i + 1) % 96, (j + 1) % 96, (k + 1) % 96
    a = (vol[i, j, k] * (1 - fx) + vol[i1, j, k] * fx) * (1 - fy) + (vol[i, j1, k] * (1 - fx) + vol[i1, j1, k] * fx) * fy
    b = (vol[i, j, k1] * (1 - fx) + vol[i1, j, k1] * fx) * (1 - fy) + (vol[i, j1, k1] * (1 - fx) + vol[i1, j1, k1] * fx) * fy
    return a * (1 - fz) + b * fz


Z0, Z1 = 1150.0, 2050.0


CM, CN = 24576.0, 1024                                                          # the cloud map covers +-24.6 km


@njit(parallel=True, fastmath=True, cache=True)
def _cover(cl, cover, drift, puffs):
    """Where clouds are this frame, seen from above: noise plus the placed banks."""
    out = np.empty((CN, CN), np.float32); st = 2 * CM / CN
    for i in prange(CN):
        for j in range(CN):
            x = j * st - CM; y = i * st - CM; b = _cl(cl, (x + drift) / 14000, y / 14000, 0) - (1.75 - 2.3 * cover)
            for p in range(puffs.shape[0]):
                r2 = ((x - puffs[p, 0]) ** 2 + (y - puffs[p, 1]) ** 2) / (puffs[p, 2] ** 2)
                if r2 < 6: b += puffs[p, 3] * math.exp(-r2)
            out[i, j] = b
    return out


@njit(fastmath=True, inline='always')
def _dens(cm, vol, x, y, z, drift, fine):
    u = (z - Z0) / (Z1 - Z0)
    if u <= 0 or u >= 1: return 0.0
    top = 1 - (u - .22) / .78 if u > .22 else u / .22                                            # flat base, domed top
    v = _bil(cm, (x + CM) * (CN / (2 * CM)), (y + CM) * (CN / (2 * CM)), CN) * .85 + (top - 1) * 1.25
    if v < -1.45: return 0.0
    v += .62 * _v3(vol, (x + drift) / 2300, y / 2300, z / 2300)
    if v < -.62: return 0.0
    if fine >= 0: v += .26 * _v3(vol, (x + drift) / 620, y / 620, z / 620)
    if fine > 0 and v > -.4: v += fine * _v3(vol, (x + drift) / 190, y / 190, z / 190)
    return min(max(v * 1.5, 0.0), 1.0)


@njit(fastmath=True, inline='always')
def _shade(cm, x, y):
    u = min(max(_bil(cm, (x + CM) * (CN / (2 * CM)), (y + CM) * (CN / (2 * CM)), CN) * .8 + .62, 0.0), 1.0); return u * u * (3 - 2 * u)


@njit(fastmath=True, inline='always')
def _sky(dx, dy, dz, L):
    sd = max(dx * L[0] + dy * L[1] + dz * L[2], 0.0); c = (dx * L[3] + dy * L[4]) / (math.sqrt(dx * dx + dy * dy) + 1e-6) * .5 + .5; c = c * c
    e = max(dz, 0.0); g = math.exp(-e * 5.2); gl = .16 * sd ** 5 + .40 * sd ** 36
    r = L[11] + (L[8] + (L[5] - L[8]) * c - L[11]) * g + gl * 1.5; gg = L[12] + (L[9] + (L[6] - L[9]) * c - L[12]) * g + gl; b = L[13] + (L[10] + (L[7] - L[10]) * c - L[13]) * g + gl * .5
    return r, gg, b


@njit(fastmath=True, inline='always')
def _ign(x, y): v = .06711056 * x + .00583715 * y; v = 52.9829189 * (v - math.floor(v)); return v - math.floor(v)


# ---------------------------------------------------------------- the two passes: ground at full size, clouds at half size
@njit(parallel=True, fastmath=True, cache=True)
def _ground(acc, W, H, cams, h, cl, vol, m0, m1, m2, m3, m4, m5, m6, half, L, cm, haze, seed, a0, a1, a2, D, box):
    nh = h.shape[0]; ch = nh / (2 * half); zmax = 560.0; S = cams.shape[0]; ox5 = 5.588238 * (seed % 64)
    for r in prange(H):
        for c in range(W):
            R = G = B = 0.0; n0 = _ign(c + ox5, r + ox5)
            for s in range(S):
                q = cams[s]; jx = ((s * .754877 + n0) % 1.0) - .5; jy = ((s * .569840 + n0 * 7.0) % 1.0) - .5
                px = (c + .5 + jx - W * .5) * q[12]; py = -(r + .5 + jy - H * .5) * q[12]
                dx = q[3] + px * q[6] + py * q[9]; dy = q[4] + px * q[7] + py * q[10]; dz = q[5] + px * q[8] + py * q[11]
                il = 1 / math.sqrt(dx * dx + dy * dy + dz * dz); dx *= il; dy *= il; dz *= il; ox, oy, oz = q[0], q[1], q[2]
                if dz > -1.5e-3:
                    cr, cg, cb = _sky(dx, dy, dz, L); R += cr; G += cg; B += cb; continue
                t = (zmax - oz) / dz if oz > zmax else 0.0; k = 1 / (-dz + 1.35 * math.sqrt(1 - dz * dz)); tend = -oz / dz; hh = 0.0
                for _ in range(90):
                    gx = (ox + dx * t + half) * ch; gy = (half - oy - dy * t) * ch
                    if t >= tend: break
                    hh = _bil(h, gx, gy, nh) if (0 <= gx < nh and 0 <= gy < nh) else 0.0; gap = oz + dz * t - max(hh, 0.0)
                    if gap < 0.35 + t * 2e-4: break
                    t += max(gap * k, 0.5 + t * 1e-4)
                if hh <= .3: t = tend                                                                    # over water: land exactly on the sea
                t = min(t, tend); x, y, z = ox + dx * t, oy + dy * t, oz + dz * t; foot = t * q[12] / max(-dz, 0.22) ** .7
                lod = math.log2(max(foot / (2 * half / m0.shape[0]), 1.0)) + jx * .9 + .05; l = min(max(int(lod + .5), 0), 6)
                M = m0 if l == 0 else m1 if l == 1 else m2 if l == 2 else m3 if l == 3 else m4 if l == 4 else m5 if l == 5 else m6
                n = M.shape[0]; u = (x + half) / (2 * half) * n - .5; v = (half - y) / (2 * half) * n - .5
                ed = max(abs(x), abs(y)) - half * .90; out = min(max(ed / (half * .10), 0.0), 1.0); out = out * out * (3 - 2 * out)
                u = min(max(u, 0.0), n - 1.001); v = min(max(v, 0.0), n - 1.001); i, j = int(v), int(u); fy, fx = v - i, u - j
                w00, w01, w10, w11 = (1 - fx) * (1 - fy), fx * (1 - fy), (1 - fx) * fy, fx * fy
                cr = (M[i, j, 0] * w00 + M[i, j + 1, 0] * w01 + M[i + 1, j, 0] * w10 + M[i + 1, j + 1, 0] * w11) / 65535.0
                cg = (M[i, j, 1] * w00 + M[i, j + 1, 1] * w01 + M[i + 1, j, 1] * w10 + M[i + 1, j + 1, 1] * w11) / 65535.0
                cb = (M[i, j, 2] * w00 + M[i, j + 1, 2] * w01 + M[i + 1, j, 2] * w10 + M[i + 1, j + 1, 2] * w11) / 65535.0
                cr = cr * cr * 4; cg = cg * cg * 4; cb = cb * cb * 4
                cr += (DEEP[0] - cr) * out; cg += (DEEP[1] - cg) * out; cb += (DEEP[2] - cb) * out              # open sea past the map edge
                f = (1500 - z) / L[2]; sh = 1 - .42 * _shade(cm, x + L[0] * f, y + L[1] * f)                # cloud shadow at this spot
                if z < 0.6:                                                                              # sea: sky mirror and the long sun path
                    w1 = _cl(cl, x / 9000, y / 6500, 1); w2 = _cl(cl, y / 260, x / 310, 1) * math.exp(-foot / .35) + .35 * _cl(cl, x / 1900, y / 1500, 1) * math.exp(-foot / 2.6) + .22 * w1; vz = -dz
                    hx, hy, hz = L[0] - dx, L[1] - dy, L[2] - dz; il = 1 / math.sqrt(hx * hx + hy * hy + hz * hz); hx *= il; hy *= il; hz *= il
                    sg = .0135 * min(max(1 + .07 * w1, .6), 1.4); P = math.exp(-(1 - hz * hz) / (hz * hz) / sg) / (3.1416 * sg * hz ** 4); fh = 1 - min(max(-(dx * hx + dy * hy + dz * hz), 0.0), 1.0)
                    sp = min((.02 + .98 * fh ** 5) * P / (4 * max(vz, .10)), 1.5) * max(1 + .5 * w2, .1) * sh * .62
                    fr = .02 + .55 * (1 - vz) ** 5; kr, kg, kb = _sky(dx, dy, max(-dz, .06) + .05, L)
                    g = (.55 + .45 * sh) * (1 + .10 * w1); cr *= g; cg *= g; cb *= g
                    cr += (kr * .85 - cr) * fr + sp * L[14]; cg += (kg * .85 - cg) * fr + sp * L[15]; cb += (kb * .85 - cb) * fr + sp * L[16]
                else: cr *= sh; cg *= sh; cb *= min(sh * 1.08, 1.0)
                for e in range(D.shape[0]):                                                              # letters lying on the world
                    op = D[e, 16]
                    if op <= 0 or c < box[e, 0] or c > box[e, 1] or r < box[e, 2] or r > box[e, 3]: continue
                    tw = t
                    if D[e, 17] > -1e8:                                                                  # floats level at its own height
                        tw = (D[e, 17] - oz) / dz
                        if tw <= 0 or tw > t: continue
                    ex = ox + dx * tw - D[e, 0]; ey = oy + dy * tw - D[e, 1]; du = (ex * D[e, 2] + ey * D[e, 3]) / D[e, 4]; dv = (ey * D[e, 2] - ex * D[e, 3]) / D[e, 5]
                    if abs(du) < 1 and abs(dv) < 1:
                        lv = foot / (2 * D[e, 4] / D[e, 8]); g = a0 if lv < 1.5 else a1 if lv < 3 else a2; m = 1.0 if lv < 1.5 else .5 if lv < 3 else .25
                        tx = (D[e, 6] + (du * .5 + .5) * D[e, 8]) * m - .5; ty = (D[e, 7] + (.5 - dv * .5) * D[e, 9]) * m - .5; i, j = int(max(ty, 0)), int(max(tx, 0)); fy, fx = ty - i, tx - j
                        i1, j1 = min(i + 1, g.shape[0] - 1), min(j + 1, g.shape[1] - 1)
                        al = ((g[i, j, 0] * (1 - fx) + g[i, j1, 0] * fx) * (1 - fy) + (g[i1, j, 0] * (1 - fx) + g[i1, j1, 0] * fx) * fy) / 255.0 * op
                        ds = 1 - .42 * op * ((g[i, j, 1] * (1 - fx) + g[i, j1, 1] * fx) * (1 - fy) + (g[i1, j, 1] * (1 - fx) + g[i1, j1, 1] * fx) * fy) / 255.0
                        cr *= ds; cg *= ds; cb *= ds; w = min(max(du * .5 + .5, 0.0), 1.0)
                        cr += (D[e, 10] + (D[e, 13] - D[e, 10]) * w - cr) * al; cg += (D[e, 11] + (D[e, 14] - D[e, 11]) * w - cg) * al; cb += (D[e, 12] + (D[e, 15] - D[e, 12]) * w - cb) * al
                od = haze * t * 1900.0 / max(oz, 1.0) * (1 - math.exp(-oz / 1900.0)); a = 1 - math.exp(-od); kr, kg, kb = _sky(dx, dy, 0.0, L)
                R += cr + (kr * .92 - cr) * a; G += cg + (kg * .92 - cg) * a; B += cb + (kb * .92 - cb) * a
            acc[r, c, 0] = R / S; acc[r, c, 1] = G / S; acc[r, c, 2] = B / S


@njit(parallel=True, fastmath=True, cache=True)
def _clouds(out, W, H, cams, cm, vol, L, haze, drift, seed, m):
    S = cams.shape[0]; K = 26; ox5 = 5.588238 * (seed % 64)
    for r in prange(H):
        for c in range(W):
            R = G = B = TR = 0.0; n0 = _ign(c + ox5, r + ox5)
            for s in range(S):
                q = cams[s]; px = (c + .5 - W * .5 + ((s * .754877 + n0) % 1.0) - .5) * q[12] * m; py = -(r + .5 - H * .5 + ((s * .56984 + n0 * 3) % 1.0) - .5) * q[12] * m
                dx = q[3] + px * q[6] + py * q[9]; dy = q[4] + px * q[7] + py * q[10]; dz = q[5] + px * q[8] + py * q[11]; il = 1 / math.sqrt(dx * dx + dy * dy + dz * dz); dx *= il; dy *= il; dz *= il
                tr = 1.0; ar = ag = ab = 0.0; ox, oy, oz = q[0], q[1], q[2]
                if abs(dz) < 1e-4: dz = 1e-4
                ta = (Z0 - oz) / dz; tb = (Z1 - oz) / dz
                if ta > tb: ta, tb = tb, ta
                ta = max(ta, 0.0); tb = min(tb, ta + 7000.0)
                if tb > ta and ta < 40000:
                    ss = max(dx * L[0] + dy * L[1] + dz * L[2], 0.0); ph = .74 + .62 * ss ** 3 + .9 * ss ** 14; st = (tb - ta) / K; tt = ta + st * ((s * .618034 + n0) % 1.0)
                    for _ in range(K):
                        x, y, z = ox + dx * tt, oy + dy * tt, oz + dz * tt; fine = .15 * max(1 - tt / 3200.0, 0.0); d = _dens(cm, vol, x, y, z, drift, fine)
                        if d > 0.004:
                            l = 0.0
                            for g, wt in ((70.0, .9), (210.0, 1.4), (520.0, 1.6)): l += wt * _dens(cm, vol, x + L[0] * g, y + L[1] * g, z + L[2] * g, drift, -1.0)
                            li = (math.exp(-.85 * l) * .82 + math.exp(-.22 * l) * .22) * (1 - .35 * math.exp(-d * 5)) * ph; al = 1 - math.exp(-d * st * .0095); f = tr * al * min(tt / 90.0, 1.0); up = (z - Z0) / (Z1 - Z0); am = .60 + .55 * up
                            ar += f * (li * L[14] + am * L[17]); ag += f * (li * L[15] + am * L[18]); ab += f * (li * L[16] + am * L[19]); tr -= f
                            if tr < .015: break
                        tt += st
                    if tr < .999:
                        f = math.exp(-haze * ta * .75); kr, kg, kb = _sky(dx, dy, 0.0, L); w = 1 - tr; ar = ar * f + kr * .92 * w * (1 - f); ag = ag * f + kg * .92 * w * (1 - f); ab = ab * f + kb * .92 * w * (1 - f)
                R += ar; G += ag; B += ab; TR += tr
            out[r, c, 0] = R / S; out[r, c, 1] = G / S; out[r, c, 2] = B / S; out[r, c, 3] = TR / S


# ---------------------------------------------------------------- camera, words, frames
def camera(k, W):
    p, y = math.radians(k['pitch']), math.radians(k['yaw']); f = np.array([math.sin(y) * math.cos(p), math.cos(y) * math.cos(p), math.sin(p)])
    rt = np.array([math.cos(y), -math.sin(y), 0.0]); up = np.cross(rt, f); ro = math.radians(k.get('roll', 0)); rt, up = rt * math.cos(ro) + up * math.sin(ro), up * math.cos(ro) - rt * math.sin(ro)
    return np.array([k['x'], k['y'], k['alt'], *f, *rt, *up, 2 * math.tan(math.radians(k['fov']) / 2) / W], np.float32)


def project(k, W, H, x, y, z=0.0):
    """Screen position of a world point, or None behind the camera."""
    c = camera(k, W).astype(np.float64); v = np.array([x, y, z]) - c[:3]; d = v @ c[3:6]; return None if d <= 1 else (float(v @ c[6:9] / d / c[12] + W / 2), float(H / 2 - v @ c[9:12] / d / c[12]))


class Path:
    """Smooth curve through the keys (rounded corners, no overshoot in height); altitude moves in log scale so zooms feel even."""
    F = ('x', 'y', 'alt', 'pitch', 'yaw', 'roll', 'fov')
    def __init__(s, keys):
        from scipy.interpolate import PchipInterpolator, CubicSpline
        s.t0, s.t1 = keys[0]['t'], keys[-1]['t']; T = [k['t'] for k in keys]; v = lambda f: [math.log(k['alt']) if f == 'alt' else k.get(f, 0) for k in keys]
        s.c = {f: CubicSpline(T, v(f), bc_type='natural') if len(T) > 2 and keys[0].get('soft', True) else PchipInterpolator(T, v(f)) for f in s.F}
    def __call__(s, t): t = min(max(t, s.t0), s.t1); o = {f: float(c(t)) for f, c in s.c.items()}; o['alt'] = math.exp(o['alt']); return o


def words(W):
    """Letters as an atlas (shape + soft shadow) and one row of placement numbers per word."""
    from PIL import Image, ImageDraw, ImageFont
    if not W: z = np.zeros((4, 4, 2), np.uint8); return (z, z, z), np.zeros((0, 18), np.float32)
    tiles, rows = [], []; lin = lambda h: [(int(h[i:i + 2], 16) / 255) ** 2.2 for i in (1, 3, 5)]
    for w in W:
        f = ImageFont.truetype(w.get('font') or f'{HOME}/fonts/BarlowCondensed-SemiBold.ttf', 220)
        if w.get('weight'): f.set_variation_by_axes([w['weight']] if np.isscalar(w['weight']) else w['weight'])
        sp = w.get('space', .04) * 220; T = w['text']; X = [f.getlength(T[:i + 1]) - f.getlength(T[i]) + sp * i for i in range(len(T))]; x0, y0, x1, y1 = f.getbbox(T); pad = 56; im = Image.new('L', (int(X[-1] + f.getlength(T[-1])) + 2 * pad, y1 - y0 + 2 * pad)); d = ImageDraw.Draw(im)
        for c, x in zip(T, X): d.text((pad + x, pad - y0), c, 255, font=f)
        a = np.array(im); s = np.clip(cv2.GaussianBlur(a, (0, 0), 15).astype(np.float32) * 1.7, 0, 255).astype(np.uint8); a = np.stack([a, s], -1); h, n = a.shape[:2]; a = np.pad(a, ((0, -h % 8), (0, -n % 8), (0, 0))); tiles.append(a)
        g = w.get('glow', 1.25); th = math.radians(w['yaw']); hw = w['width'] / 2 * a.shape[1] / (n - 2 * pad); rows.append([w['x'], w['y'], math.cos(th), -math.sin(th), hw, hw * a.shape[0] / a.shape[1] * w.get('tall', 1.0), 0, 0, a.shape[1], a.shape[0], *(v * g for v in lin(w.get('color', '#ffffff'))), *(v * g for v in lin(w.get('color2', w.get('color', '#ffffff')))), 0, w.get('z', -1e9)])
    A = np.zeros((sum(a.shape[0] for a in tiles) + 8, max(a.shape[1] for a in tiles), 2), np.uint8); y = 0
    for a, r in zip(tiles, rows): A[y:y + a.shape[0], :a.shape[1]] = a; r[7] = y; y += a.shape[0]
    B = cv2.resize(A, None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA); return (A, B, cv2.resize(B, None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA)), np.array(rows, np.float32)


class World:
    @staticmethod
    def boxes(cams, W, H, D):
        """Screen box of every word over the frame's sub-cameras, so pixels far from a word skip it."""
        o = np.empty((len(D), 4), np.int32)
        for i, d in enumerate(D):
            p = []
            for k in cams:
                for a, b in ((-1, -1), (-1, 1), (1, -1), (1, 1)): p.append(project(k, W, H, d[0] + a * d[4] * d[2] - b * d[5] * d[3], d[1] + a * d[4] * d[3] + b * d[5] * d[2], max(d[17], 0.0)))
            o[i] = (0, W, 0, H) if any(q is None for q in p) or d[17] < -1e8 and abs(d[0]) < 4300 and abs(d[1]) < 4300 else [min(max(v, -1e6), 1e6) for v in (min(q[0] for q in p) - 4, max(q[0] for q in p) + 4, min(q[1] for q in p) - 4, max(q[1] for q in p) + 4)]
        return o

    def __init__(s, d):
        s.meta = json.load(open(f'{d}/world.json')); s.h = np.load(f'{d}/h.npy'); s.cl = np.load(f'{d}/cloud.npy'); s.vol = np.load(f'{d}/vol.npy'); n = s.meta['levels']
        s.m = [np.load(f'{d}/mip{min(i, n - 1)}.npy') for i in range(7)]; s.half = s.meta['size_m'] / 2; s.L = look(s.meta['look'])

    def frame(s, cams, W, H, clouds=.3, haze=2.2e-5, drift=0., seed=0, exposure=1.0, puffs=(), atlas=None, rows=None):
        C = np.stack([camera(c, W) for c in cams]); P = np.array(puffs, np.float32).reshape(-1, 4); at, D = (atlas, rows) if atlas is not None else words([]); cm = _cover(s.cl, clouds, drift, P)
        g = np.empty((H, W, 3), np.float32); _ground(g, W, H, C, s.h, s.cl, s.vol, *s.m, s.half, s.L, cm, haze, seed, *at, D, s.boxes(cams, W, H, D))
        w, h = W // 3, H // 3; c = np.empty((h, w, 4), np.float32); _clouds(c, w, h, C, cm, s.vol, s.L, haze, drift, seed, 3.0); c = cv2.resize(cv2.GaussianBlur(c, (0, 0), 1.1), (W, H), interpolation=cv2.INTER_CUBIC); g = np.maximum(g * c[..., 3:] + c[..., :3], 0)
        x = g * exposure; x = x * (2.51 * x + .03) / (x * (2.43 * x + .59) + .14)                               # filmic curve
        l = x.mean(-1, keepdims=True); x = np.clip(l + (x - l) * 1.14, 0, 1) ** (1 / 2.2)
        return (x * 255 + np.random.default_rng(seed).random((H, W, 1), np.float32)).clip(0, 255).astype(np.uint8)


class Flight:
    """A flight.json opened for rendering: frame(i) gives frame i of the clip."""
    def __init__(s, world, path, scale=1.0, sub=None):
        s.p = json.load(open(path)) if isinstance(path, str) else path; s.w = World(world); s.fps = s.p.get('fps', 60); s.W, s.H = (int(v * scale) // 4 * 4 for v in s.p.get('size', [1920, 1080])); s.path = Path(s.p['keys']); s.sub = sub or s.p.get('sub', 4); s.at, s.rows = words(s.p.get('words'))
    def opac(s, t):
        r = s.rows.copy()
        for i, w in enumerate(s.p.get('words') or []): u = min(max((t - w.get('in', 0)) / w.get('fade', .3), 0), 1); v = min(max((w.get('out', 1e9) - t) / w.get('fade', .3), 0), 1); r[i, 16] = (u * u * (3 - 2 * u)) * (v * v * (3 - 2 * v)) * w.get('opacity', 1)
        return r
    def puffs(s, t): return [q[:3] + [q[3] if len(q) < 5 else q[3] + (q[6] - q[3]) * min(max((t - q[4]) / (q[5] - q[4]), 0), 1)] for q in s.p.get('puffs', ())]
    def frame(s, i, still=False):
        p = s.p; t = i / s.fps; cams = [s.path(t if still else t + ((k + .5) / s.sub - .5) * .55 / s.fps) for k in range(s.sub)]
        return s.w.frame(cams, s.W, s.H, p.get('clouds', .3), p.get('haze', 2.2e-5), p.get('drift0', 0) + p.get('drift', 60.) * t, i, p.get('exposure', 1.0), s.puffs(t), s.at, s.opac(t))


def render(world, path, out, sub=None, scale=1.0, start=None, end=None):
    f = Flight(world, path, scale, sub); n0 = int(round((start if start is not None else f.path.t0) * f.fps)); n1 = int(round((end if end is not None else f.path.t1) * f.fps)); t0 = time.time()
    if out.endswith('.mp4'): from .video import Writer; w = Writer(out, f.W, f.H, f.fps)
    else: os.makedirs(out, exist_ok=True); w = None
    for i in range(n0, n1):
        o = f'{out}/{i:05d}.png'
        if w is None and os.path.exists(o): continue
        im = f.frame(i); w(im) if w else cv2.imwrite(o, im[..., ::-1], [cv2.IMWRITE_PNG_COMPRESSION, 1])
    if w: w.close()
    print(f'{n1 - n0} frames {f.W}x{f.H} in {time.time() - t0:.0f}s ({(time.time() - t0) / max(n1 - n0, 1):.2f}s each) -> {out}')


if __name__ == '__main__':
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); sp = a.add_subparsers(dest='cmd', required=True)
    b = sp.add_parser('bake'); [b.add_argument(x, required=True) for x in ('--color', '--height', '--out')]; b.add_argument('--sea', type=float, default=32500); b.add_argument('--size-m', type=float, default=8192); b.add_argument('--exaggerate', type=float, default=1.9); b.add_argument('--look', default='gold', choices=LOOKS); b.add_argument('--sun', help='azimuth,elevation')
    r = sp.add_parser('render'); s = sp.add_parser('still'); [q.add_argument(x, required=True) for q in (r, s) for x in ('--world', '--path', '--out')]; [q.add_argument('--sub', type=int) for q in (r, s)]; [q.add_argument('--scale', type=float, default=1) for q in (r, s)]
    r.add_argument('--start', type=float); r.add_argument('--end', type=float); s.add_argument('--t', type=float, nargs='+', required=True); o = a.parse_args()
    if o.cmd == 'bake': bake(o.color, o.height, o.out, o.size_m, o.sea, o.exaggerate, kind=o.look, sun=o.sun and [float(v) for v in o.sun.split(',')])
    elif o.cmd == 'render': render(o.world, o.path, o.out, o.sub, o.scale, o.start, o.end)
    else:
        f = Flight(o.world, o.path, o.scale, o.sub); f.w.frame([f.path(0)], 64, 36)
        for i, t in enumerate(o.t): c = time.time(); p = o.out if len(o.t) == 1 else f'{os.path.splitext(o.out)[0]}_{i}.png'; cv2.imwrite(p, f.frame(int(round(t * f.fps)), True)[..., ::-1]); print(f'{p} {time.time() - c:.2f}s')
