"""Frame-exact helpers shared by the tools: read, write, stretch."""
import json, subprocess
import numpy as np


def probe(p):
    j = json.loads(subprocess.check_output(['ffprobe', '-v', 'error', '-show_streams', '-show_format', '-of', 'json', p])); v = next(s for s in j['streams'] if s['codec_type'] == 'video'); a = next((s for s in j['streams'] if s['codec_type'] == 'audio'), None)
    n, d = map(int, v['avg_frame_rate'].split('/')); rot = next((abs(int(s.get('rotation', 0))) for s in v.get('side_data_list', []) if 'rotation' in s), 0); w, h = v['width'], v['height']
    return {'w': h if rot % 180 else w, 'h': w if rot % 180 else h, 'fps': n / max(d, 1), 'rfr': v['r_frame_rate'], 'frames': int(v.get('nb_frames', 0) or 0), 'dur': float(j['format']['duration']), 'codec': v['codec_name'], 'pix': v['pix_fmt'], 'mbps': int(j['format'].get('bit_rate', 0)) / 1e6, 'bytes': int(j['format']['size']), 'audio': a and {'codec': a['codec_name'], 'sr': int(a['sample_rate']), 'ch': a['channels'], 'dur': float(a.get('duration', 0) or 0)}}


def sound(p, sr=48000, mono=False, start=0.0, dur=None):
    """Audio of any file, video included, as float32 (2, n) or (n,)."""
    b = subprocess.run(['ffmpeg', '-v', 'error', '-ss', f'{start:.6f}', '-i', p, '-vn'] + (['-t', f'{dur:.6f}'] if dur else []) + ['-ac', '1' if mono else '2', '-ar', str(sr), '-f', 'f32le', '-'], capture_output=True, check=True).stdout
    y = np.frombuffer(b, np.float32); return y.copy() if mono else y.reshape(-1, 2).T.copy()


def frames(p, w, h, start=0.0, n=None, vf=None, pix='rgb24', fps=None, hdr=True):
    """Yield frames as arrays; seeking is frame-accurate. HDR recordings of a phone come out as a normal bright picture (`hdr=False`: as stored)."""
    from . import hdr as _hdr
    f = ','.join(x for x in (_hdr.vf(p) if hdr else None, vf, f'fps={fps}' if fps else None, f'scale={w}:{h}:flags=lanczos+accurate_rnd') if x); c = 1 if pix == 'gray' else 3
    cmd = ['ffmpeg', '-v', 'error', '-ss', f'{start:.6f}', '-i', p, '-an', '-vf', f] + (['-frames:v', str(n)] if n else []) + ['-f', 'rawvideo', '-pix_fmt', pix, '-']; q = subprocess.Popen(cmd, stdout=subprocess.PIPE, bufsize=1 << 24)
    try:
        while len(b := q.stdout.read(w * h * c)) == w * h * c: yield np.frombuffer(b, np.uint8).reshape((h, w) if c == 1 else (h, w, 3))
    finally: q.kill(); q.wait()


class Writer:
    """Near-lossless intermediate; `master=True` writes the upload file (needs audio)."""
    def __init__(s, p, w, h, fps=60, audio=None, master=False, mbps=20):
        v = ['-c:v', 'libx264', '-preset', 'slow', '-profile:v', 'high', '-b:v', f'{mbps}M', '-maxrate', f'{mbps * 1.4:.0f}M', '-bufsize', f'{mbps * 2}M', '-g', str(int(fps)), '-bf', '2'] if master else ['-c:v', 'libx264', '-preset', 'veryfast', '-crf', '8', '-g', '15']
        s.q = subprocess.Popen(['ffmpeg', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{w}x{h}', '-r', str(fps), '-i', '-'] + (['-i', audio] if audio else []) + ['-vf', 'scale=out_color_matrix=bt709:out_range=tv:flags=accurate_rnd,format=yuv420p', '-colorspace', 'bt709', '-color_primaries', 'bt709', '-color_trc', 'bt709', '-color_range', 'tv'] + v + (['-c:a', 'aac', '-b:a', '320k', '-ar', '48000'] if audio else []) + ['-movflags', '+faststart', p], stdin=subprocess.PIPE); s.n = 0; s.shape = (h, w, 3)
    def __call__(s, im):
        if im.shape != s.shape: raise ValueError(f'frame {s.n} is {im.shape}, expected {s.shape}')
        s.q.stdin.write(np.ascontiguousarray(im, np.uint8).tobytes()); s.n += 1
    def close(s):
        s.q.stdin.close()
        if s.q.wait(): raise RuntimeError('ffmpeg failed while writing')
