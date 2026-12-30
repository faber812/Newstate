"""Swaps corrected pieces inside a finished film. Only the groups of pictures round them are encoded anew, the rest is copied bit for bit.

  python -m studio.patch film.mp4 new.mp4 --pieces projects/<name>/tmp/seg --length 36 22 23 60
  python -m studio.patch film.mp4 new.mp4 --pieces ... --sound mix.wav 22        (a new sound as well)
Pieces are files NNN.mp4 of --length frames each, piece n holds the frames n*length ... n*length+length-1.
A 70 s film takes about half a minute instead of nine. Use the --crf the film was made with.
"""
import argparse, os, shutil, subprocess, tempfile


def ask(p, *a): return subprocess.run(['ffprobe', '-v', 'error', '-select_streams', 'v', *a, '-of', 'csv=p=0', p], capture_output=True, text=True, check=True).stdout.split()


def patch(film, out, pieces, which, length=36, crf=18, sound=None, fps=60):
    run = lambda *a: subprocess.run(['ffmpeg', '-v', 'error', '-y', *map(str, a)], check=True); D = tempfile.mkdtemp(); q = [l.split(',') for l in ask(film, '-show_entries', 'packet=pts_time,flags')]; N = len(q)
    K = sorted(round(float(a) * fps) for a, f, *_ in q if f.startswith('K')) + [N]; R, L, at = [], [], 0
    for n in sorted(set(which)):
        a, b = max(k for k in K if k <= length * n), min(k for k in K if k >= min(length * (n + 1), N))
        if R and a <= R[-1][1]: R[-1][1] = max(b, R[-1][1])
        else: R.append([a, b])
    def copy(a, b): p = f'{D}/{a:06d}.mp4'; run('-ss', f'{a / fps:.6f}', '-i', film, '-map', '0:v', '-c', 'copy', '-frames:v', b - a, '-avoid_negative_ts', 'make_zero', '-video_track_timescale', 15360, p); L.append((p, b - a))
    def make(a, b):
        n0 = a // length; l = f'{D}/{a:06d}.txt'; open(l, 'w').write(''.join(f"file '{os.path.abspath(pieces)}/{n:03d}.mp4'\n" for n in range(n0, (b - 1) // length + 1))); p = f'{D}/{a:06d}.mp4'
        run('-f', 'concat', '-safe', 0, '-i', l, '-vf', f'trim=start_frame={a - length * n0}:end_frame={b - length * n0},setpts=PTS-STARTPTS', '-c:v', 'libx264', '-preset', 'slow', '-profile:v', 'high', '-crf', crf, '-maxrate', '28M', '-bufsize', '42M', '-g', 60, '-bf', 3, '-pix_fmt', 'yuv420p', '-colorspace', 'bt709', '-color_primaries', 'bt709', '-color_trc', 'bt709', '-color_range', 'tv', '-video_track_timescale', 15360, p); L.append((p, b - a))
    try:
        for a, b in R:
            if a > at: copy(at, a)
            make(a, b); at = b
        if at < N: copy(at, N)
        for p, n in L:
            c = int(ask(p, '-count_packets', '-show_entries', 'stream=nb_read_packets')[0].strip(',')); assert c == n, f'{p}: {c} frames instead of {n}'
        open(f'{D}/all.txt', 'w').write(''.join(f"file '{p}'\nduration {n / fps:.6f}\n" for p, n in L))
        run('-f', 'concat', '-safe', 0, '-i', f'{D}/all.txt', '-i', sound or film, '-map', '0:v', '-map', '1:a', '-c:v', 'copy', *(['-c:a', 'aac', '-b:a', '320k', '-ar', 48000] if sound else ['-c:a', 'copy']), '-movflags', '+faststart', out)
    finally: shutil.rmtree(D, ignore_errors=True)
    t = sorted(float(x.strip(',')) for x in ask(out, '-show_entries', 'packet=pts_time')); assert len(t) == N and all(abs((b - a) * fps - 1) < .06 for a, b in zip(t, t[1:])), 'the frames of the new film are not evenly spaced'; return R


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); p.add_argument('film'); p.add_argument('out'); p.add_argument('which', nargs='+', type=int); p.add_argument('--pieces', required=True); p.add_argument('--length', type=int, default=36); p.add_argument('--crf', type=float, default=18); p.add_argument('--sound'); a = p.parse_args()
    r = patch(a.film, a.out, a.pieces, a.which, a.length, a.crf, a.sound); print('encoded anew', ', '.join(f'{x / 60:.2f}-{y / 60:.2f} s' for x, y in r), '->', a.out)
