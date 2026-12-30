"""Flowers for a kill: a field grows round the place in a wave, changes colour in a wave, bursts into petals towards the camera.

Used from a scene script together with studio.raster:
  F = Field(centre, radius, density, seed, keep=function(x, y) -> bool mask); tri = F.at(t, eye)  -> triangles for raster.Scene.light
  B = Burst(points, eye, forward, t0); tri = B.at(t)
World: x right, y forward, z up, metres, z = 0 on the ground.
"""
import math
import numpy as np
from .raster import place

ease = lambda u: np.clip(u, 0, 1) ** 2 * (3 - 2 * np.clip(u, 0, 1))


def pop(u, over=1.35):
    """0..1 with a small overshoot, the way a plant springs up in a sped-up film."""
    u = np.clip(u, 0, 1); c = over; v = u - 1; return np.where(u <= 0, 0, 1 + (c + 1) * v ** 3 + c * v ** 2)


class Mesh:
    """tv: open xyz + closed xyz, tn: normals, tc: r g b, bend weight, share of the plant's own colour, mix outer/inner colour"""
    def __init__(s): s.v, s.n, s.c, s.t = [], [], [], []
    def grid(s, P, Q, col, w, q, m):
        """P, Q: (a, b, 3) open and closed positions; col (a, b, 3); w, q, m (a, b)"""
        a, b = P.shape[:2]; k = sum(len(x) for x in s.v); gu, gv = np.gradient(P, axis=0), np.gradient(P, axis=1); n = np.cross(gv, gu); n /= np.linalg.norm(n, axis=-1, keepdims=True) + 1e-9
        s.v.append(np.concatenate([P, Q], -1).reshape(-1, 6)); s.n.append(n.reshape(-1, 3)); s.c.append(np.concatenate([col, w[..., None], q[..., None], m[..., None]], -1).reshape(-1, 6))
        i, j = np.meshgrid(np.arange(a - 1), np.arange(b - 1), indexing='ij'); i, j = i.ravel(), j.ravel(); f = lambda y, x: k + y * b + x
        s.t.append(np.concatenate([np.stack([f(i, j), f(i, j + 1), f(i + 1, j)], 1), np.stack([f(i + 1, j), f(i, j + 1), f(i + 1, j + 1)], 1)]))
    def done(s): return [np.concatenate(x).astype(np.float32) for x in (s.v, s.n, s.c)] + [np.concatenate(s.t).astype(np.int32)]


def rot(P, a): c, d = math.cos(a), math.sin(a); return np.stack([P[..., 0] * c - P[..., 1] * d, P[..., 0] * d + P[..., 1] * c, P[..., 2]], -1)


def petal(L, W, a, b, cup=.28, droop=.35, teeth=.06, seed=0):
    """One cosmos petal along +y: wide blunt end with teeth, soft folds along its length."""
    r = np.random.default_rng(seed); u = np.linspace(0, 1, a)[:, None]; v = np.linspace(-1, 1, b)[None]; half = W * (.10 + .90 * np.sin(np.minimum(u, .86) / .86 * math.pi / 2) ** 1.15) * (1 - .22 * np.clip((u - .8) / .2, 0, 1) ** 2)
    ln = u * (1 - teeth * (np.cos(v * math.pi * 1.5) < .2) * (u > .95)) - .07 * v ** 2 * u; y = L * ln; x = half * v; z = L * (cup * u - droop * cup * 1.9 * u ** 2.4) + W * .20 * v ** 2 * u - W * .07 * np.cos(v * math.pi * 2.5) * u * (b > 4)
    z = z + L * .05 * r.normal() * u ** 2; return np.stack([np.broadcast_to(x, y.shape), y, z], -1), u * np.ones_like(v), v * np.ones_like(u)


def flower(lod, seed=0):
    """Cosmos: 8 petals, gold heart, thin stem with a few leaves. Unit size: 1 = height of the head over the ground, petals .33"""
    r = np.random.default_rng(seed); M = Mesh(); a, b = ((6, 5), (4, 3), (3, 2))[lod]; H = 1.0; L, W = .335, .128; lean = np.array([0, 0, H])
    tilt = .32; ct, st = math.cos(tilt), math.sin(tilt)
    def head(P): return np.stack([P[..., 0], P[..., 1] * ct - P[..., 2] * st, P[..., 1] * st + P[..., 2] * ct], -1) + lean   # the head looks a little to one side
    for i in range(8):
        P, u, v = petal(L * r.uniform(.93, 1.05), W * r.uniform(.94, 1.08), a, b, seed=seed * 31 + i, cup=.24 + .07 * (i % 2)); P = rot(P, i * math.pi / 4 + r.normal() * .05); P[..., 2] += .012 * (i % 2) + .02
        rad = .05 * np.sin(np.minimum(u * 1.2, 1) * math.pi * .8); an = i * math.pi / 4 + math.pi / 2 + v * .5; Q = np.stack([np.cos(an) * rad, np.sin(an) * rad, .02 + u * L * .62], -1)
        shade = (.80 + .20 * u) * (1 - .10 * np.abs(np.sin(v * math.pi * 2.0)) * (b > 4)) * r.uniform(.94, 1.03); M.grid(head(P), head(Q), np.repeat(shade[..., None], 3, -1), np.ones_like(u), np.ones_like(u), np.clip(1.15 - u * 1.9, 0, 1) ** 1.5)
    k = (10, 7, 5)[lod]; e = (4, 3, 2)[lod]; ph = np.linspace(0, math.pi / 2, e)[:, None]; an = np.linspace(0, 2 * math.pi, k + 1)[None]; R = .068; P = np.stack([R * np.cos(ph) * np.cos(an), R * np.cos(ph) * np.sin(an), .035 + R * .75 * np.sin(ph) * np.ones_like(an)], -1)
    g = (np.array([.95, .56, .05]) * (.62 + .38 * np.sin(ph))[..., None]) * np.ones_like(an)[..., None] * (1 + .16 * np.cos(an * 5) * np.cos(ph * 3))[..., None]; z = np.zeros(P.shape[:2]); M.grid(head(P), head(P * [.5, .5, 1]), g, z + 1, z, z)
    m = (7, 4, 2)[lod]; t = np.linspace(0, 1, m); cx, cy = .05 * np.sin(t * 2.6), .03 * np.sin(t * 3.6 + .6) - .03 * math.sin(.6)
    if lod < 2: q = np.linspace(0, 2 * math.pi, 4)[None]; rr = (.0125 - .004 * t)[:, None]; P = np.stack([cx[:, None] + rr * np.cos(q), cy[:, None] + rr * np.sin(q), t[:, None] * (H - .01) * np.ones_like(q)], -1)
    else: q = np.array([[-1, 1]]); rr = (.016 - .004 * t)[:, None]; P = np.stack([cx[:, None] + rr * q, cy[:, None] + 0 * q, t[:, None] * H * np.ones_like(q)], -1)
    end = np.array([cx[-1], cy[-1], 0]); P = P - end * t[:, None, None]; dark = (.32 + .68 * ease(t * 1.3))[:, None, None]; z = np.zeros(P.shape[:2]); M.grid(P, P, np.array([.23, .36, .08]) * dark * np.ones(P.shape), z + (t ** 1.0)[:, None], z, z)
    for i in range((9, 6, 3)[lod]):                                                       # feathery leaves
        h0 = r.uniform(.12, .74); an = r.uniform(0, 6.28); ln = r.uniform(.20, .36); n = 3 if lod else 4; u = np.linspace(0, 1, n)[:, None]; v = np.array([[-1, 1]]); wd = .020 * (1 - u ** 2) + .002
        P = np.stack([wd * v, .01 + ln * u * np.ones_like(v), h0 + ln * (.75 * u - .55 * u * u) * np.ones_like(v)], -1); P = rot(P, an); z = np.zeros(P.shape[:2]); d = (.35 + .65 * ease(h0 * 1.4)) * (.85 + .3 * u); M.grid(P, P * [.4, .4, 1], np.array([.25, .42, .09]) * d[..., None] * np.ones(P.shape), z + h0, z, z)
    return M.done()


def ribbon(p, side, wd):
    """Strip along the curve p (n, 3), `side` across it, half width wd (n,)"""
    return np.stack([p - side * wd[:, None], p + side * wd[:, None]], 1)


def lily(lod, seed=0):
    """Spider lily: a ring of florets, each with six curled petals and long threads, on a bare stem. 1 = height of the head"""
    r = np.random.default_rng(seed); M = Mesh(); H = np.array([0, 0, 1.0]); up = np.array([0, 0, 1.0]); nf, n, m = ((7, 7, 6), (6, 5, 4), (5, 4, 3), (5, 3, 2))[lod]; fat = (.86, 1.1, 1.7, 3.2)[lod]; u = np.linspace(0, 1, n); us = np.linspace(0, 1, m)
    def arc(a, q, L, p0, p1, k): z = np.linspace(0, 1, 33); an = p0 + (p1 - p0) * z ** 1.15; st = np.cos(an)[:, None] * a + np.sin(an)[:, None] * q; c = np.concatenate([[[0, 0, 0]], np.cumsum((st[1:] + st[:-1]) / 2, 0) / 32]) * L; return np.stack([np.interp(np.linspace(0, 1, k), z, c[:, j]) for j in range(3)], 1)
    for f in range(nf):
        an = 2 * math.pi * f / nf + r.normal() * .12; el = r.uniform(.25, .75); a = np.array([math.cos(an) * math.cos(el), math.sin(an) * math.cos(el), math.sin(el)]); q0 = np.cross(a, up); q0 /= np.linalg.norm(q0); q1 = np.cross(q0, a); base = H + a * .03
        for k in range((6, 6, 4, 2)[lod]):
            t = 2 * math.pi * k / (6, 6, 4, 2)[lod] + r.normal() * .1; q = q0 * math.cos(t) + q1 * math.sin(t); c = arc(a, q, r.uniform(.225, .28), .25, r.uniform(2.8, 3.8), n); sd = np.cross(a, q); wd = fat * .0135 * (np.sin(math.pi * np.clip(u * .93 + .05, 0, 1)) ** .7) + .0012; P = ribbon(base + c, sd + .35 * a * np.sin(u * 9 + k)[:, None], wd); Q = ribbon(H + up * u[:, None] * .15 + a * .022 * np.sin(u * 3.0)[:, None], sd, wd * .6); d = (.74 + .26 * u) * r.uniform(.88, 1.05); o = np.ones((n, 2)); M.grid(P, Q, np.repeat((d[:, None] * o)[..., None], 3, -1), o, o, np.clip(1.2 - u * 2.2, 0, 1)[:, None] * o)
        for k in range((6, 4, 2, 0)[lod]):
            sw = (k - 2.5) * .16 + r.normal() * .05; b = a * math.cos(sw) + q0 * math.sin(sw); c = arc(b, up, r.uniform(.30, .40), -.15, r.uniform(1.0, 1.5), m); wd = fat * (.0030 - .0012 * us); P = ribbon(base + c, q0, wd); Q = ribbon(H + up * us[:, None] * .17, q0, wd); o = np.ones((m, 2)); M.grid(P, Q, np.repeat(((.86 + .14 * us)[:, None] * o)[..., None], 3, -1), o, o, 0 * o)
            if lod == 0: e = base + c[-1]; g = ribbon(np.stack([e - q0 * .010, e + q0 * .010]), up, np.array([.0045, .0045])); M.grid(g, g * 0 + H, np.ones((2, 2, 3)) * [.95, .62, .10], np.ones((2, 2)), np.zeros((2, 2)), np.zeros((2, 2)))
    m = (6, 4, 3, 2)[lod]; t = np.linspace(0, 1, m); bend = r.normal(0, .05, 2); cx, cy = bend[0] * np.sin(t * math.pi), bend[1] * np.sin(t * math.pi); dark = (.34 + .66 * ease(t * 1.3))[:, None, None]
    if lod < 2: q = np.linspace(0, 2 * math.pi, 4)[None]; P = np.stack([cx[:, None] + .0115 * np.cos(q), cy[:, None] + .0115 * np.sin(q), t[:, None] * 1.02 * np.ones_like(q)], -1)
    else: q = np.array([[-1, 1]]); P = np.stack([cx[:, None] + .015 * q, cy[:, None] + 0 * q, t[:, None] * 1.02 * np.ones_like(q)], -1)
    z = np.zeros(P.shape[:2]); M.grid(P, P, np.array([.20, .34, .075]) * dark * np.ones(P.shape), z + t[:, None], z, z); return M.done()


def tuft(blades=7, seg=4, seed=0):
    """A tuft of grass, 1 = its height"""
    r = np.random.default_rng(seed); M = Mesh()
    for i in range(blades):
        an, h, ln, wd = r.uniform(0, 6.28), r.uniform(.55, 1.05), r.uniform(.18, .55), r.uniform(.018, .032); u = np.linspace(0, 1, seg)[:, None]; v = np.array([[-1, 1]]); w = wd * (1 - u ** 1.7) + .0015
        P = np.stack([w * v, .05 * r.normal() + ln * u ** 2 * np.ones_like(v), h * (u - .16 * u ** 3) * np.ones_like(v)], -1); P = rot(P, an) + np.array([r.normal() * .06, r.normal() * .06, 0]); z = np.zeros(P.shape[:2]); d = .22 + .78 * ease(u * 1.15); c = np.array([.27, .40, .075]) * r.uniform(.8, 1.2, 3) ** .5
        M.grid(P, P, c * d[..., None] * np.ones(P.shape), z + u, z, z)
    return M.done()


class Field:
    """Flowers and grass round `centre`. times: grow = when the wave starts, speed = metres per second of the wave"""
    def __init__(s, centre, radius, flowers=16., grass=26., seed=1, keep=None, size=(.42, .62), t_grow=0., speed=11., t_turn=None, turn_speed=9., white=((.90, .88, .94), (.72, .60, .90)), colour=((.36, .07, .92), (.17, .015, .55)), ground=None, dur=.42, kind=None, alt=None, thin=None):
        r = np.random.default_rng(seed); s.c = np.asarray(centre, float); s.t0, s.sp, s.t1, s.sp1, s.w, s.col, s.dur = t_grow, speed, t_turn, turn_speed, np.array(white, np.float32), np.array(colour, np.float32), dur
        def spread(per):
            st = 1 / math.sqrt(per); n = int(radius / st) + 1; g = np.stack(np.meshgrid(np.arange(-n, n + 1), np.arange(-n, n + 1)), -1).reshape(-1, 2) * st + r.uniform(-.48, .48, ((2 * n + 1) ** 2, 2)) * st; d = np.hypot(g[:, 0], g[:, 1]); g = g[(d < radius * (1 - .25 * r.random(len(g))))]; g = g + s.c[:2]
            if keep is not None: g = g[keep(g[:, 0], g[:, 1])]
            if thin is not None: g = g[r.random(len(g)) < thin(g[:, 0], g[:, 1])]
            return g
        s.P = [spread(flowers), spread(grass)]; s.r = r; s.T = [[(kind or lily)(l, k) for k in range(3)] for l in range(4)]; s.G = [tuft(8, 4, 7), tuft(6, 3, 8), tuft(9, 4, 9)]; s.kind = [r.integers(0, 3, len(p)) for p in s.P]; s.yaw = [r.uniform(0, 6.28, len(p)) for p in s.P]; s.tilt = [r.normal(0, .10, len(p)) for p in s.P]; s.td = [r.uniform(0, 6.28, len(p)) for p in s.P]
        s.size = [r.uniform(*size, len(s.P[0])), r.uniform(.24, .46, len(s.P[1]))]; s.j = [r.uniform(0, 1, len(p)) for p in s.P]; s.dist = [np.hypot(*(p - s.c[:2]).T) for p in s.P]; s.ph = [r.uniform(0, 6.28, len(p)) for p in s.P]; s.br = r.uniform(.80, 1.08, (len(s.P[0]), 1)); s.hue = r.random((len(s.P[0]), 1)) ** 2; s.alt = np.array(colour if alt is None else alt, np.float32); s.ground = ground
        s.z = [np.zeros(len(p)) if ground is None else ground(p[:, 0], p[:, 1]) for p in s.P]
    def heads(s, t=1e9): return np.concatenate([s.P[0], (s.z[0] + s.size[0])[:, None]], 1)
    def at(s, t, eye, gone=None, near=(3.0, 6.5, 13.)):
        """Triangles (v, n, colour) at time t. gone: 0..1 per flower, petals already torn off"""
        eye = np.asarray(eye, float); V, N, C = [], [], []; wind = lambda p, ph: .045 * np.sin(t * 2.1 + p[:, 0] * .9 + ph * .3) + .02 * np.sin(t * 5.3 + ph)
        def put(T, idx, g, kind_scale):
            if not len(idx): return
            i = kind_scale; p = s.P[i][idx]; tv, tn, tc, ti = T; n = len(idx) * len(ti); v, m, c = (np.empty((n, 3, 3), np.float32) for _ in range(3)); tint = s.tint(t)[idx] if i == 0 else np.ones((len(idx), 6), np.float32)
            place(tv, tn, tc, ti, np.concatenate([p, s.z[i][idx][:, None]], 1).astype(np.float32), s.yaw[i][idx].astype(np.float32), s.tilt[i][idx].astype(np.float32), s.td[i][idx].astype(np.float32), s.size[i][idx].astype(np.float32), g[idx].astype(np.float32), tint, wind(p, s.ph[i][idx]).astype(np.float32), v, m, c)
            k = v[:, 0, 2] > -1e8; V.append(v[k]); N.append(m[k]); C.append(c[k])
        d = np.hypot(s.P[0][:, 0] - eye[0], s.P[0][:, 1] - eye[1]); u = (t - s.t0 - s.dist[0] / s.sp - .10 * s.j[0]) / s.dur; h = pop(u); o = ease((u - .55 - .25 * s.j[0]) / .75) * (1 if gone is None else 1); g = np.stack([h, o], 1); lod = np.searchsorted(np.array(near), d)
        if gone is not None: g[:, 1] = o * (1 - gone); 
        for l in range(4):
            for k in range(3): put(s.T[l][k], np.where((lod == l) & (s.kind[0] == k) & (h > .01))[0], g, 0)
        u = (t - s.t0 + .10 - s.dist[1] / (s.sp * 1.15) - .08 * s.j[1]) / (s.dur * .8); h = pop(u, 1.0); g = np.stack([h, np.ones_like(h)], 1)
        for k in range(3): put(s.G[k], np.where((s.kind[1] == k) & (h > .01))[0], g, 1)
        return (np.concatenate(V), np.concatenate(N), np.concatenate(C)) if V else (np.zeros((0, 3, 3), np.float32),) * 3
    def tint(s, t):
        a = np.zeros(len(s.P[0])) if s.t1 is None else ease((t - s.t1 - s.dist[0] / s.sp1 - .06 * s.j[0]) / .22); a = a[:, None]; return ((np.concatenate([s.w[0], s.w[1]])[None] * (1 - a) + (np.concatenate([s.col[0], s.col[1]])[None] * (1 - s.hue) + np.concatenate([s.alt[0], s.alt[1]])[None] * s.hue) * a) * s.br).astype(np.float32)


class Burst:
    """Loose petals: they leave the flower heads at t0, rush at the lens and pass it."""
    def __init__(s, P, eye, fwd, t0, n=2600, seed=5, colour=((.36, .07, .92), (.17, .015, .55)), second=(.95, .56, .05), share=.10, L=.17, W=.075, reach=.42, spread=.9, late=.16):
        r = np.random.default_rng(seed); s.t0 = t0; i = r.integers(0, len(P), n); s.p = P[i] + r.normal(0, .06, (n, 3)); s.eye = np.asarray(eye, float); f = np.asarray(fwd, float); f = f / np.linalg.norm(f); rt = np.cross(f, [0, 0, 1.]); rt /= np.linalg.norm(rt); up = np.cross(rt, f); a = r.uniform(0, 6.28, n); q = spread * np.sqrt(r.random(n)); s.aim = s.eye - f * r.uniform(.2, 1.4, n)[:, None] + rt * (np.cos(a) * q * 1.7)[:, None] + up * (np.sin(a) * q)[:, None]
        s.dur = reach * r.uniform(.72, 1.35, n); s.dl = late * r.random(n) ** 1.5; s.ax = r.normal(0, 1, (n, 3)); s.ax /= np.linalg.norm(s.ax, axis=1, keepdims=True); s.w = r.uniform(4, 13, n) * r.choice([-1, 1], n); s.a0 = r.uniform(0, 6.28, n); s.curl = r.normal(0, .35, (n, 3)); s.sz = r.uniform(.7, 1.25, n); g = r.random(n) < share
        c = np.where(g[:, None], np.array([*second, *second])[None] * .95, np.concatenate([np.array(colour[0]), np.array(colour[1])])[None]) * r.uniform(.8, 1.12, (n, 1)); P0, u, v = petal(L, W, 4, 3, cup=.30, seed=seed); M = Mesh(); M.grid(P0 - [0, L / 2, 0], P0, np.repeat((.82 + .18 * u)[..., None], 3, -1), u * 0, u * 0 + 1, np.clip(1.1 - u * 1.7, 0, 1)); s.tv, s.tn, s.tc, s.ti = M.done(); s.c = c.astype(np.float32)
    def verts(s, t, k):
        u = np.maximum((t - s.t0 - s.dl[k]) / s.dur[k], 0); e = .18 * u + .82 * u ** 2.2; p = s.p[k] + (s.aim[k] - s.p[k]) * e[:, None] + s.curl[k] * (np.sin(np.minimum(u, 1) * math.pi) * .8)[:, None] + np.array([0, 0, .55]) * (np.sin(np.clip(u * 1.4, 0, 1) * math.pi) * .8)[:, None]
        a = s.a0[k] + s.w[k] * (t - s.t0); x, y, z = s.ax[k].T; c, d = np.cos(a), np.sin(a); q = 1 - c; R = np.stack([np.stack([c + x * x * q, x * y * q - z * d, x * z * q + y * d], -1), np.stack([y * x * q + z * d, c + y * y * q, y * z * q - x * d], -1), np.stack([z * x * q - y * d, z * y * q + x * d, c + z * z * q], -1)], 1)
        g = (s.sz[k] * np.clip(u * 6, 0, 1))[:, None, None]; f = lambda A: A[:, s.ti].reshape(-1, 3, 3).astype(np.float32); return f(np.einsum('nij,vj->nvi', R, s.tv[:, :3]) * g + p[:, None]), f(np.einsum('nij,vj->nvi', R, s.tn))
    def at(s, t, t1=None):
        """v, normals, colours and, with t1, v at the end of the exposure"""
        q = lambda x: (x - s.t0 - s.dl) / s.dur; k = np.where((q(t if t1 is None else t1) > 0) & (q(t) < 1.7))[0]
        if not len(k): z = np.zeros((0, 3, 3), np.float32); return (z,) * (3 if t1 is None else 4)
        V, N = s.verts(t, k); m = s.tc[:, 5][None, :, None]; C = (s.tc[None, :, :3] * (s.c[k][:, None, :3] * (1 - m) + s.c[k][:, None, 3:] * m))[:, s.ti].reshape(-1, 3, 3).astype(np.float32); return (V, N, C) if t1 is None else (V, N, C, s.verts(t1, k)[0])
