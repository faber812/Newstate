"""Cloud transitions: a shot goes into a sunlit cloud by depth, far things first and the player last; the next one comes out of it.

Used by `studio.cut`: {"cloud_out": 36} on a shot sinks its last 36 frames into cloud, {"cloud_in": 30} brings its first 30 out.
Wanted for the "one shot" look: fight -> cloud -> island flight -> cloud -> fight. Depth costs about 2-4 s per third frame.
"""
import cv2, numpy as np
FOG = np.array([238, 231, 227], np.float32)


def ss(v, a, b): u = min(max((v - a) / (b - a), 0), 1); return u * u * (3 - 2 * u)


class Cloud:
    def __init__(s, W, H, color=FOG, seed=7):
        s.W, s.H, s.c = W, H, np.array(color, np.float32); h, w = H // 2, W // 2; Y, X = np.mgrid[0:h, 0:w].astype(np.float32); s.x = (X - w / 2) / w; s.y = (Y - h / 2) / w
        N = 1024; rng = np.random.default_rng(seed); q = np.fft.fftfreq(N) * N; f = np.hypot(*np.meshgrid(q, q)); s.n = []
        for lo, p in ((2.2, 1.72), (9, 1.45)): z = np.fft.ifft2(np.fft.fft2(rng.standard_normal((N, N))) * np.where(f < lo, 0, 1 / np.maximum(f, 1) ** p)).real; s.n.append(((z - z.mean()) / z.std()).astype(np.float32))

    def noise(s, t, k, z, ox, oy): g = .9 * 2 ** -(z * t); return cv2.remap(s.n[k], ((s.x * g * .5 + ox) % 1 * 1023).astype(np.float32), ((s.y * g * .5 + oy) % 1 * 1023).astype(np.float32), cv2.INTER_LINEAR)

    def inside(s, t):
        """The white-out itself: bright, softly uneven, never a flat card."""
        n = cv2.GaussianBlur(s.noise(t, 0, .8, .31, .17), (0, 0), 6); return s.c * (1 + np.clip(cv2.resize(n, (s.W, s.H), interpolation=cv2.INTER_CUBIC)[..., None], -2.2, 2.2) * .022 * np.array([.8, 1., 1.25], np.float32))

    def over(s, im, d, u, t, back=None, toward=.9):
        """Frame `im` with inverse depth `d` (1 = nearest), `u` 0..1 deep in cloud, `t` seconds since the cloud began. toward<0 pulls away."""
        if u <= 0: return im
        d = cv2.resize(d.astype(np.float32), (s.W // 2, s.H // 2), interpolation=cv2.INTER_AREA); n = s.noise(t, 0, toward, .31, .17) * .5 + s.noise(t, 1, toward, .62, .41) * .2
        tau = (.10 / (d + .10)) ** .8 * np.exp(n) * (np.exp(5.2 * u) - 1) * .11; a = 1 - np.exp(-tau) * (1 - ss(u, .55, 1)); a = cv2.resize(cv2.GaussianBlur(a, (0, 0), 1.5), (s.W, s.H), interpolation=cv2.INTER_LINEAR)[..., None]
        x = im.astype(np.float32); back = s.inside(t) if back is None else back; return np.clip(x + (back - x) * a + .5, 0, 255).astype(np.uint8)


def sink(F, cloud, out=True, every=3):
    """List of frames -> the same frames going into the cloud (out=True) or coming out of it."""
    from .freeze import depth
    n = len(F); D = {k: cv2.resize(depth(F[k], 518), (cloud.W // 2, cloud.H // 2), interpolation=cv2.INTER_AREA) for k in sorted({*range(0, n, every), n - 1})}; K = sorted(D); R = []
    for i, f in enumerate(F):
        b = next(k for k in K if k >= i); a = max(k for k in K if k <= i); d = D[a] if a == b else D[a] + (D[b] - D[a]) * ((i - a) / (b - a)); u = (i + 1) / (n + 1); R.append(cloud.over(f, d, u if out else 1 - u, i / 60))
    return R
