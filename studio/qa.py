"""Check a finished video before anyone sees it. Exit code 1 means: do not send.

  python -m studio.qa final.mp4 [--still 12.1-13.0 ...] [--kills 4.10,6.52] [--sheet qa.jpg]
Finds dark or black stretches, frozen picture, one-frame glitches, drops, clipping, silence, late kills.
--kills are the seconds when the deciding shot lands (the feed line comes about 0.1 s later), --still marks intentional
freezes. --nosong is for a version whose song is added in the app: loudness, first music and silence are not judged there.
A clean report is not taste: look at the sheet and run the critic as well.
"""
import argparse, subprocess, sys
import cv2, numpy as np, librosa, pyloudnorm
from scipy.signal import resample_poly
from .video import frames, probe, sound


def runs(m, k):
    d = np.diff(np.r_[0, m.astype(int), 0]); return [(a, b) for a, b in zip(np.where(d == 1)[0], np.where(d == -1)[0]) if b - a >= k]


def check(p, still=(), kills=(), sheet=None, song=True):
    bad, note = [], []; i = probe(p); fps = i['fps']; dec = subprocess.Popen(['ffmpeg', '-v', 'error', '-i', p, '-f', 'null', '-'], stderr=subprocess.PIPE, text=True)
    if (i['w'], i['h']) not in ((1920, 1080), (1080, 1920)): bad.append(f"size {i['w']}x{i['h']}")
    if abs(fps - 60) > .01: note.append(f'{fps:.2f} fps')
    if i['pix'] != 'yuv420p': bad.append(f"pixel format {i['pix']} will not play everywhere")
    F = np.stack(list(frames(p, 160, 90, pix='gray'))).astype(np.float32); n = len(F); lum = F.mean((1, 2)); d = np.abs(np.diff(F, axis=0)).mean((1, 2)); t = lambda f: f'{f / fps:.2f}s'
    for a, b in runs(lum < 22, int(.12 * fps)): bad.append(f'black {t(a)}-{t(b)}')
    for a, b in runs(lum < 48, int(.8 * fps)): note.append(f'dark {t(a)}-{t(b)} (mean {lum[a:b].mean():.0f}/255)')
    for a, b in runs(d < .06, int(.10 * fps)):
        if not any(x - .05 <= a / fps and b / fps <= y + .05 for x, y in still): bad.append(f'frozen picture {t(a)}-{t(b)}')
    dup = d < .06; rep = runs((np.convolve(dup, np.ones(int(fps)), 'same') / fps > .30), int(.5 * fps))
    for a, b in rep: note.append(f'stutter: over 30% repeated frames {t(a)}-{t(b)}')
    one = [k + 1 for k in np.where(dup)[0] if not any(x - .05 <= k / fps <= y + .05 for x, y in still)]
    if 0 < len(one) <= 12: note.append('repeated frames, draw them anew with slowmo: ' + ', '.join(f'{t(k)} (frame {k})' for k in one))
    for k in range(1, n - 1):                                 # odd frame out: unlike both neighbours, which match each other
        s = np.abs(F[k + 1] - F[k - 1]).mean()
        if min(d[k - 1], d[k]) > 9 and s < .35 * min(d[k - 1], d[k]): bad.append(f'one-frame glitch {t(k)}')
    if not i['audio']: bad.append('no sound'); y = None
    else:
        sr = 48000; y = sound(p, sr); L = pyloudnorm.Meter(sr).integrated_loudness(y.T); pk = 20 * np.log10(np.abs(resample_poly(y, 4, 1, axis=1)).max() + 1e-9); e = np.sqrt(np.convolve((y ** 2).mean(0), np.ones(2400) / 2400, 'same'))
        if pk > -.3: bad.append(f'clipping, true peak {pk:.1f} dB')
        if song and not -15 <= L <= -8: bad.append(f'loudness {L:.1f} LUFS')
        if song and e[2400:9600].max() < .01: bad.append('no music in the first 0.2 s')
        for a, b in runs(e < .003, int(.25 * sr)) if song else ():
            if b < len(e) - .3 * sr: bad.append(f'silence {a / sr:.2f}-{b / sr:.2f}s')
        if abs(y.shape[1] / sr - n / fps) > .06: bad.append(f'sound {y.shape[1] / sr:.2f}s, picture {n / fps:.2f}s')
        note.append(f'{L:.1f} LUFS, true peak {pk:.1f} dB')
        on = librosa.onset.onset_strength(y=y.mean(0), sr=sr, hop_length=240, n_fft=960)
        for k in kills:
            # automatic fire puts the next shot 60-90 ms later and often louder: the nearest clear hit counts, not the strongest
            c = int(k * 200); w = on[max(c - 16, 0):c + 24]; top = [i for i in range(len(w)) if w[i] >= .6 * w.max() and w[i] == w[max(i - 2, 0):i + 3].max()]
            o = min(((i - min(c, 16)) * 5 for i in top), key=abs)
            if w.max() < 2.5 * np.median(on): note.append(f'kill {k:.2f}s: no hit in the sound near it')
            elif abs(o) > 45: bad.append(f'kill {k:.2f}s: sound is {o:+d} ms off')
    if sheet:
        N = 40; idx = np.linspace(0, n - 1, N).astype(int); T = []; sel = '+'.join(f'eq(n,{k})' for k in idx)
        for k, f in zip(idx, frames(p, 384, 216, vf=f"select='{sel}',setpts=N/{fps:.6f}/TB")): f = f.copy(); cv2.putText(f, t(k), (6, 208), 0, .6, (0, 0, 0), 4); cv2.putText(f, t(k), (6, 208), 0, .6, (255, 255, 255), 1); T.append(f)
        T += [np.zeros_like(T[0])] * (-len(T) % 5); cv2.imwrite(sheet, np.vstack([np.hstack(T[r:r + 5]) for r in range(0, len(T), 5)])[..., ::-1])
    err = dec.communicate()[1].strip()
    if err: bad.append(f'decode errors: {err[:120]}')
    note.insert(0, f"{i['w']}x{i['h']} {fps:.0f} fps, {n} frames, {n / fps:.2f}s, {i['mbps']:.1f} Mbit/s, {i['bytes'] / 1e6:.0f} MB"); return bad, note


if __name__ == '__main__':
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); a.add_argument('file'); a.add_argument('--still', nargs='*', default=[]); a.add_argument('--kills', default=''); a.add_argument('--sheet'); a.add_argument('--nosong', action='store_true'); o = a.parse_args()
    b, n = check(o.file, [tuple(map(float, s.split('-'))) for s in o.still], [float(x) for x in o.kills.split(',') if x], o.sheet, not o.nosong); print('\n'.join(['  ' + x for x in n] + ['FAIL ' + x for x in b] + ([] if b else ['PASS']))); sys.exit(bool(b))
