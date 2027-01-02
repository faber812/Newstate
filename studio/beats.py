"""Music map: tempo, beats, bars, bass hits, energy and drops.

  python -m studio.beats song.wav --out music.json [--start 0 --end 46]
Cut on `bars`, put kills on `hits` or `beats`, save the biggest move for a `drop`.
The grid sits on the body of the bass drum. `attack_ms` says how far before it (minus) the drums are first heard: lay the song so
that this moment, not the grid, falls on the frame of the kill, or the sound runs ahead of the picture.
"""
import argparse, json
import numpy as np, librosa
from scipy.signal import butter, find_peaks, sosfiltfilt
from .video import sound


def attack(path, beats, sr=44100, w=90):
    """ms from the beat grid to the first sound of the drums: the bright part of the song folded over all beats"""
    y = sound(path, sr, True); e = np.convolve(sosfiltfilt(butter(2, [2000, 12000], 'bandpass', fs=sr, output='sos'), y) ** 2, np.ones(88) / 88, 'same'); R = sr // 1000; o = []
    for t in beats:
        i = int((t - w / 1000) * sr); c = e[i:i + 2 * w * R]
        if i >= 0 and len(c) == 2 * w * R and c.mean() > 0: o.append(c.reshape(-1, R).mean(1) / c.mean())
    if len(o) < 8: return None
    c = 10 * np.log10(np.mean(o, 0) + 1e-9); q = w // 2; lo = np.median(c[:q]); hi = c[q:w + 20].max()
    return int(np.where(c[q:] > (lo + hi) / 2)[0][0] + q - w) if hi - lo > 2 else None


def analyse(path, start=0.0, end=None):
    sr = 22050; y = sound(path, sr, True, start, None if end is None else end - start); hop = 256; fr = sr / hop
    start = start + (2048 / 4 + hop / 2) / sr                      # a Hann window sees an attack a quarter-window early (measured: 30 ms)
    S = np.abs(librosa.stft(y, n_fft=2048, hop_length=hop)); f = librosa.fft_frequencies(sr=sr, n_fft=2048)
    flux = lambda lo, hi: np.r_[0, np.maximum(np.diff(np.log1p(30 * S[(f >= lo) & (f < hi)]), axis=1), 0).mean(0)]
    onset = flux(30, 11000); low = flux(30, 130); tempo, bt = librosa.beat.beat_track(onset_envelope=onset + low, sr=sr, hop_length=hop, trim=False); tempo = float(np.atleast_1d(tempo)[0])
    # refine: fit a constant grid to the detected beats, songs from a DAW have one tempo
    bt = np.asarray(bt, float); k = np.arange(len(bt)); bpm_fit = len(bt) > 8
    if bpm_fit:
        env = np.interp; best = (-1, 0, 0); per0 = np.median(np.diff(bt))
        for per in np.linspace(per0 * .985, per0 * 1.015, 241):
            ph = np.arange(0, per, .5); g = ph[:, None] + per * np.arange(int(len(onset) / per) - 1)[None]; sc = env(g, np.arange(len(onset)), onset + 1.5 * low).mean(1); i = int(sc.argmax())
            if sc[i] > best[0]: best = (sc[i], per, ph[i])
        per, ph = best[1:]; grid = np.arange(ph, len(onset), per); err = np.abs(grid[:, None] - bt[None]).min(1)
        if np.median(err) < .12 * per: bt = grid; tempo = 60 * fr / per
    beats = bt / fr
    lb = np.interp(bt, np.arange(len(low)), np.convolve(low, np.ones(5) / 5, 'same')); harm = np.interp(bt, np.arange(len(onset)), onset); ph = int(np.argmax([(lb[i::4] + .5 * harm[i::4]).mean() for i in range(4)])) if len(bt) >= 8 else 0
    pk, pr = find_peaks(low, height=np.percentile(low, 88), distance=int(.11 * fr)); mx = low.max() or 1
    rms = librosa.feature.rms(S=S, frame_length=2048, hop_length=hop)[0]; win = int(2 * fr); db = 20 * np.log10(np.convolve(rms, np.ones(win) / win, 'same') + 1e-6)
    bars = beats[ph::4]; bi = np.clip((bars * fr).astype(int), 0, len(rms) - 1); e = lambda a, b: 20 * np.log10(rms[max(a, 0):max(b, 1)].mean() + 1e-6) if b > a >= 0 else None; drops = []
    lrms = np.sqrt((S[(f >= 30) & (f < 130)] ** 2).mean(0))
    for t, i in zip(bars, bi):
        w = int(2.0 * fr)
        if i > w // 2 and i + w < len(rms): drops.append((float(20 * np.log10((lrms[i:i + w].mean() + 1e-6) / (lrms[max(i - w, 0):i].mean() + 1e-6)) * .6 + e(i, i + w) - e(max(i - w, 0), i)), float(t)))
    drops = [{'t': round(t + start, 3), 'jump_db': round(s, 1)} for s, t in sorted(drops, reverse=True)[:5] if s > 2.0]
    r = lambda a: [round(float(x) + start, 3) for x in a]
    return {'song': path, 'tempo': round(tempo, 2), 'attack_ms': attack(path, r(beats)), 'beats': r(beats), 'bars': r(bars), 'hits': [{'t': round(p / fr + start, 3), 's': round(float(h / mx), 2)} for p, h in zip(pk, pr['peak_heights'])], 'drops': drops, 'energy_db': [round(float(db[int(t * fr)]), 1) for t in np.arange(0, len(db) / fr - .01, 1.0)]}


if __name__ == '__main__':
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); a.add_argument('song'); a.add_argument('--out', default='music.json'); a.add_argument('--start', type=float, default=0); a.add_argument('--end', type=float); o = a.parse_args()
    m = analyse(o.song, o.start, o.end); json.dump(m, open(o.out, 'w')); print(f"{m['tempo']} BPM, {len(m['beats'])} beats, {len(m['bars'])} bars, {len(m['hits'])} bass hits, drums first heard {m['attack_ms']} ms from the grid; drops {m['drops']}\nenergy/s {m['energy_db']}")
