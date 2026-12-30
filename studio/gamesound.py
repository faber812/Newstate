"""Only the game from a recording: voice chat and the old background music go, shots and cars stay.

  python -m studio.gamesound src.mp4 --in 0 --out-at 14 --out game.wav [--hits hits.json]
Two steps: a separation model takes the voices out, then the steady bed under the shots (pads, hum) is measured
second by second and gated away. Prints the time of every loud hit. Recorders lag: a shot is usually heard 60-140 ms
after it is seen, so put the hits on the frames where the ammo counter drops. About 2 s of CPU per second of sound.
"""
import argparse, json
import numpy as np, soundfile as sf
from scipy.ndimage import gaussian_filter1d, maximum_filter1d, percentile_filter
from scipy.signal import butter, find_peaks, istft, sosfiltfilt, stft
from . import HOME
from .video import sound
SR = 44100


def novoice(y, threads=0):
    """(2, n) at 44.1 kHz -> the same without voices (UVR MDX-Net Inst HQ 3)."""
    import onnxruntime as ort
    N, H, F, T = 6144, 1024, 3072, 256; o = ort.SessionOptions(); o.intra_op_num_threads = threads; o.log_severity_level = 3; s = ort.InferenceSession(f'{HOME}/models/voice.onnx', o, providers=['CPUExecutionProvider']); w = np.hanning(N + 1)[:-1].astype(np.float32); C = H * (T - 1); tr = N // 2; G = C - 2 * tr
    n = y.shape[1]; pad = np.pad(y, ((0, 0), (tr, G + tr))); res = np.zeros_like(pad); ix = np.arange(T)[:, None] * H + np.arange(N)
    for i in range(0, n, G):
        c = pad[:, i:i + C]; c = np.pad(c, ((0, 0), (0, C - c.shape[1]))); X = np.fft.rfft(np.pad(c, ((0, 0), (tr, tr)), mode='reflect')[:, ix] * w, axis=-1).transpose(0, 2, 1)[:, :F]
        q = np.stack([X[0].real, X[0].imag, X[1].real, X[1].imag])[None].astype(np.float32); q[:, :, :3] = 0; r = s.run(None, {s.get_inputs()[0].name: q})[0][0]
        Z = np.zeros((2, N // 2 + 1, T), complex); Z[0, :F] = r[0] + 1j * r[1]; Z[1, :F] = r[2] + 1j * r[3]; x = np.fft.irfft(Z.transpose(0, 2, 1), n=N, axis=-1) * w; L = H * (T - 1) + N; z = np.zeros((2, L)); d = np.zeros(L)
        for t in range(T): z[:, t * H:t * H + N] += x[:, t]; d[t * H:t * H + N] += w ** 2
        z = (z / np.maximum(d, 1e-8))[:, tr:-tr]; e = min(G, res.shape[1] - i - tr); res[:, i + tr:i + tr + e] = z[:, tr:tr + e]
    return res[:, tr:tr + n] * 1.022


def nobed(x, over=2.0, floor=.03, window=2.5):
    """Gate out whatever is steady over `window` seconds; short loud sounds pass untouched."""
    N, H = 1024, 256; _, _, Z = stft(x, SR, nperseg=N, noverlap=N - H); M = np.abs(Z); k = int(window * SR / H / 4); B = np.stack([percentile_filter(m[:, ::4], 45, size=(1, k)) for m in M]); B = np.repeat(B, 4, axis=2)[:, :, :M.shape[2]]
    g = np.sqrt(np.clip(1 - (over * B / np.maximum(M, 1e-9)) ** 2, floor ** 2, 1)); g = gaussian_filter1d(g, .8, axis=1); _, y = istft(Z * g, SR, nperseg=N, noverlap=N - H); y = y[:, :x.shape[1]]; return np.pad(y, ((0, 0), (0, x.shape[1] - y.shape[1])))


def hits(y, rel=.18, gap=.055):
    """Attacks of loud broadband sounds, seconds."""
    h = np.abs(sosfiltfilt(butter(4, [1500, 9000], 'band', fs=SR, output='sos'), y.mean(0))); w = int(.004 * SR); e = np.convolve(h, np.ones(w) / w, 'same')[::44]; d = np.maximum(e[6:] - e[:-6], 0); p, _ = find_peaks(d, height=rel * np.percentile(maximum_filter1d(d, 400), 98), distance=int(gap * SR / 44)); return [round(float((i + 3) * 44 / SR), 3) for i in p]


if __name__ == '__main__':
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); a.add_argument('src'); a.add_argument('--in', dest='i', type=float, default=0); a.add_argument('--out-at', type=float); a.add_argument('--out', default='game.wav'); a.add_argument('--hits'); a.add_argument('--threads', type=int, default=0); a.add_argument('--keep-bed', action='store_true'); o = a.parse_args()
    y = sound(o.src, SR, start=o.i, dur=None if o.out_at is None else o.out_at - o.i); x = novoice(y, o.threads); v = y - x; x = x if o.keep_bed else nobed(x); sf.write(o.out, x.T, SR, subtype='PCM_24'); H = [round(t + o.i, 3) for t in hits(x)]; db = lambda q: 20 * np.log10(np.sqrt((q ** 2).mean()) + 1e-9)
    if o.hits: json.dump(H, open(o.hits, 'w'))
    print(f'{o.out}: starts at {o.i}s of the recording; voices {db(v):.0f} dB removed, game {db(x):.0f} dB\nhits: {H}')
