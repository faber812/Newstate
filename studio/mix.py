"""Final sound: the song plus game audio, nothing else.

  python -m studio.mix mix.json --out mix.wav
mix.json: {"length":46.2,"song":{"file":"song.wav","in":12.0,"gain_db":0},
  "game":[{"file":"src.wav","in":31.20,"out":33.05,"at":4.10,"gain_db":-2,"fade":0.03}, ...],
  "duck_db":3,"dips":[[9.02,4,0.06,0.18], ...],"lufs":-11,"peak_db":-1.2}
`at` is where the clip lands in the finished video. The song dips by duck_db under loud game hits.
`dips` give a kill its punch where the song is dense: second, dB, how long it holds, how long it takes to come back.
"""
import argparse, json
import numpy as np, pyloudnorm, soundfile as sf
from scipy.ndimage import maximum_filter1d, uniform_filter1d
from scipy.signal import resample_poly
from .video import sound
SR = 48000


def limit(x, ceil_db):
    """Look-ahead limiter on the 4x oversampled peak, so the true peak holds after AAC."""
    c = 10 ** (ceil_db / 20); up = np.abs(resample_poly(x, 4, 1, axis=1)).max(0)[:x.shape[1] * 4].reshape(-1, 4).max(1); n = int(.004 * SR)
    g = np.minimum(1, c / np.maximum(maximum_filter1d(up, 2 * n + 1), 1e-9)); return x * uniform_filter1d(g, n)


def mix(j):
    N = int(round(j['length'] * SR)); song = np.zeros((2, N), np.float32); s = j['song']; y = sound(s['file'], SR, start=s.get('in', 0), dur=j['length'])[:, :N]; song[:, :y.shape[1]] = y * 10 ** (s.get('gain_db', 0) / 20)
    fo = int(j.get('fade_out', .25) * SR); song[:, -fo:] *= np.linspace(1, 0, fo) ** 1.5; game = np.zeros_like(song)
    for c in j.get('game', []):
        y = sound(c['file'], SR, start=c['in'], dur=c['out'] - c['in']); f = min(int(c.get('fade', .03) * SR), y.shape[1] // 2); r = np.linspace(0, 1, f); y[:, :f] *= r; y[:, -f:] *= r[::-1]; i = int(round(c['at'] * SR)); y = y[:, :max(N - i, 0)]; game[:, i:i + y.shape[1]] += y * 10 ** (c.get('gain_db', 0) / 20)
    env = uniform_filter1d(maximum_filter1d(np.abs(game).max(0), int(.05 * SR)), int(.03 * SR)); duck = 10 ** (-j.get('duck_db', 3) * np.clip(env / .35, 0, 1) / 20)
    for t, db, h, r in j.get('dips', []): a, b = max(int((t - .008) * SR), 0), min(int((t + h + r) * SR), N); duck[a:b] *= 10 ** (np.interp(np.arange(a, b) / SR - t, [-.008, 0, h, h + r], [0, -db, -db, 0]) / 20)
    x = song * duck + game
    m = pyloudnorm.Meter(SR); t = j.get('lufs', -11)
    for _ in range(4): x = limit(x * 10 ** ((t - m.integrated_loudness(x.T)) / 20), j.get('peak_db', -1.2))
    return x.astype(np.float32), m.integrated_loudness(x.T), 20 * np.log10(np.abs(resample_poly(x, 4, 1, axis=1)).max())


if __name__ == '__main__':
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); a.add_argument('spec'); a.add_argument('--out', default='mix.wav'); o = a.parse_args(); x, l, p = mix(json.load(open(o.spec))); sf.write(o.out, x.T, SR, subtype='PCM_24'); print(f'{x.shape[1] / SR:.3f}s  {l:.1f} LUFS  true peak {p:.1f} dB -> {o.out}')
