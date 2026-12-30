"""Ready flights over Erangel: from one fight to the next, and the finale with the whole island.

  python -m studio.island hop    --from MYLTA --to "MYLTA POWER" --start 5.3 --end 9.8 --out hop.json
  python -m studio.island finale --gold "MYLTA,MYLTA POWER" --nick NICK --ask "WHERE NEXT?" --start 11.1 --end 15 --out finale.json
Places where a fight was already shown are gold, the rest are white: over a series the island turns gold.
A place that is not in the list is written NAME@x,y, metres east and north of the map centre. Times are seconds of the
video. Both flights begin and end inside a cloud. Look at a few `studio.world still` frames before rendering.
"""
import argparse, json, math
import numpy as np
from . import HOME
WHITE, GOLD = '#ffffff', '#ffa92e'
PLACES = {  # x, y; in the finale: width and height of the word, sideways shift
    'MYLTA': (2068, -584, 700, 330, 0), 'MYLTA POWER': (3182, -320, 1150, 260, 120), 'POCHINKI': (-460, 40, 1150, 330, -330), 'SCHOOL': (120, 872, 850, 330, 60), 'YASNAYA': (1309, 1738, 1050, 420, 0),
    'GEORGOPOL': (-2248, 1554, 1500, 330, 0), 'MILITARY BASE': (404, -2497, 1650, 330, -200), 'NOVOREPNOYE': (2048, -2018, 1350, 280, -150), 'STALBER': (1633, 2802, 1150, 620, 350)}


def place(s):
    n, _, at = s.strip().partition('@'); n = n.strip().upper()
    if at: x, y = map(float, at.split(',')); return n, (x, y, 130 * len(n), 330, 0)
    if n not in PLACES: raise SystemExit(f'no place "{n}": use NAME@x,y or one of {", ".join(PLACES)}')
    return n, PLACES[n]


def word(text, x, y, width, yaw, tall, t, color=WHITE, color2=None, **k): return {'text': text, 'x': round(x, 1), 'y': round(y, 1), 'width': round(width, 1), 'yaw': round(yaw, 1), 'tall': round(tall, 2), 'space': .05, 'color': color, 'color2': color2 or color, 'in': round(t, 3), 'fade': .35, **k}


def ground(x, y, r):
    """Highest land within r metres, so a level word never cuts into a hill."""
    h = np.load(f'{HOME}/maps/erangel/h.npy', mmap_mode='r'); n = h.shape[0]; q = 8192 / n; i, j, k = int((4096 - y) / q), int((x + 4096) / q), max(int(r / q), 1); return float(max(h[max(i - k, 0):i + k, max(j - k, 0):j + k].max(initial=0), 0))


def hop(a, b, t0, t1):
    """From behind place a, over it, down to place b."""
    (na, A), (nb, B) = a, b; dx, dy = B[0] - A[0], B[1] - A[1]; D = math.hypot(dx, dy); h = math.degrees(math.atan2(dx, dy)); d = np.array([dx, dy]) / D; r = np.array([d[1], -d[0]]); T = lambda u: round(t0 + (t1 - t0) * u, 3)
    up = max(1, (D + 1550) / 2720) ** .7; d, r = d * up, r * up                # a longer way is flown higher, and everything grows with it
    s = np.array(A[:2]) - 2050 * d + 190 * r; e = np.array(B[:2]) - 500 * d + 145 * r; at = lambda u: s + (e - s) * u
    keys = [dict(zip(('t', 'x', 'y', 'alt', 'pitch', 'yaw', 'fov'), (T(u), *(round(float(v), 1) for v in at(g)), round(z * up), p, round(h + w, 1), 62))) for u, g, z, p, w in ((0, 0, 1500, -44, -3.7), (.22, .22, 1800, -42, -1.7), (.51, .52, 1880, -41, 1.3), (.78, .81, 1620, -43, 5.3), (1, 1, 1300, -46, 9.3))]
    la, lb = np.array(A[:2]) + 128 * d + 468 * r, np.array(B[:2]) + 321 * d + 631 * r; wa, wb = 128 * len(na) * up, 98 * len(nb) * up; c = lambda p, R, *v: [round(float(p[0])), round(float(p[1])), round(R * up), *v]
    puffs = [c(s + 450 * d, 900, 3.4, T(.155), T(.333), -.6), c(e - 140 * d, 560, .6, T(.56), T(.77), 3.6), c(e - 280 * d, 1000, 0, T(.70), T(.822), 3.2), c(la - 350 * d, 1100, -1.6), c(lb - 100 * d + 700 * r, 1000, -1.4)]
    return {'fps': 60, 'size': [1920, 1080], 'clouds': .22, 'drift': 40, 'exposure': 1.12, 'sub': 4, 'puffs': puffs, 'keys': keys, 'words': [word(na, *la, wa, h - .7, 1.4, t0 - .3, out=t1 + .1, z=round(ground(*la, wa / 2) + 30)), word(nb, *lb, wb, h + 3.3, 1.5, T(.322), out=T(.81), z=round(ground(*lb, wb / 2) + 30))]}


START = dict(x=4120, y=-1440, alt=1480, pitch=-46, yaw=314, fov=60); STOP = dict(x=7300, y=-5300, alt=3150, pitch=-22.5, yaw=307, fov=60)      # from the south-east, against the sun


def finale(gold, nick, ask, t0, t1, colors=('#8a3dff', '#ff9a1e')):
    """Fast out of the cloud, then a long soft stop on the whole island with the question on the sea."""
    A, B = START, STOP; T = lambda s: t0 + s * (t1 - t0) / 3.9; tan = math.tan(math.radians(B['fov'] / 2))
    def pose(u): e, r = 1 - (1 - u) ** 2.1, 1 - (1 - u) ** 2.6; o = {k: A[k] + (B[k] - A[k]) * (r if k in ('pitch', 'yaw') else e) for k in A}; o['alt'] = A['alt'] * (B['alt'] / A['alt']) ** e; return {'t': round(t0 + u * (t1 - t0), 3), **{k: round(v, 2) for k, v in o.items()}}
    def face(x, y, z=0): d = math.hypot(x - B['x'], y - B['y']); return math.degrees(math.atan2(x - B['x'], y - B['y'])) % 360, .88 / math.sin(math.atan2(B['alt'] - z, d))
    def town(n, p, t, c): x, y, w, z, dx = p; a, tl = face(x, y, z); r = math.radians(a); return word(n, x + dx * math.cos(r), y - dx * math.sin(r), w, a, tl, t, c, z=z)
    def sea(n, down, across, w, t, c, c2=None, **k):
        v = math.radians(-B['pitch']) + math.atan((down - .5) * 2 * tan * 9 / 16); d, s, a = B['alt'] / math.tan(v), B['alt'] / math.sin(v), math.radians(B['yaw']); l = (across - .5) * 2 * tan * s * .97; x, y = B['x'] + d * math.sin(a) + l * math.cos(a), B['y'] + d * math.cos(a) - l * math.sin(a); return word(n, x, y, w * 2 * tan * s * .97, B['yaw'], face(x, y)[1], t, c, c2, **k)
    G = dict(gold); rest = sorted((n for n in PLACES if n not in G), key=lambda n: -math.dist(PLACES[n][:2], (B['x'], B['y']))); W = [town(n, p, T(.55), GOLD) for n, p in G.items()] + [town(n, PLACES[n], T(1.52 + .6 * (1 - i / max(len(rest) - 1, 1))), WHITE) for i, n in enumerate(rest)]
    W += [sea(ask, .80, .5, min(.0455 * len(ask), .72), T(1.2), WHITE, glow=1.5)] + ([sea(nick, .925, .5, min(.03 * len(nick), .3), T(1.82), *colors, glow=1.05)] if nick else [])
    P = [[x, y, 800, 2.8, round(T(.5), 2), round(T(2.1), 2), -1.0] for x, y in ((4250, -1600), (4800, -2270), (5400, -3000))] + [[1400, -900, 5200, -3.0], [900, -2600, 2400, -2.0], [7200, 1800, 900, 1.6], [-1800, -6200, 900, 1.5]]
    return {'fps': 60, 'size': [1920, 1080], 'clouds': .30, 'drift': 40, 'exposure': 1.12, 'haze': 1.7e-5, 'sub': 4, 'puffs': P, 'keys': [pose(i / 12) for i in range(13)], 'words': W}


if __name__ == '__main__':
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); sp = a.add_subparsers(dest='cmd', required=True); h = sp.add_parser('hop'); f = sp.add_parser('finale'); h.add_argument('--from', dest='a', required=True); h.add_argument('--to', dest='b', required=True); f.add_argument('--gold', default='', help='places separated by ;  or , when no @ is used'); f.add_argument('--nick', default=''); f.add_argument('--ask', default='WHERE NEXT?')
    [(q.add_argument('--start', type=float, required=True), q.add_argument('--end', type=float, required=True), q.add_argument('--out', required=True)) for q in (h, f)]; o = a.parse_args()
    j = hop(place(o.a), place(o.b), o.start, o.end) if o.cmd == 'hop' else finale([place(s) for s in o.gold.split(';' if '@' in o.gold or ';' in o.gold else ',') if s.strip()], o.nick, o.ask, o.start, o.end); json.dump(j, open(o.out, 'w'), indent=1); print(f"{o.out}: {j['keys'][0]['t']}-{j['keys'][-1]['t']}s, words {', '.join(w['text'] for w in j['words'])}")
