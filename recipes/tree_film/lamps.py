"""how much garland light every finished lit frame has: sudden drops mean that the wall test failed.  python lamps.py k7 ..."""
import sys,os; sys.path[:0]=['projects/ny27','.']; import cv2,numpy as np; from tl import *; from concurrent.futures import ThreadPoolExecutor
T='projects/ny27/tmp/'
def g(F):
    p=f'{T}lit/{F:05d}.png'
    if not os.path.exists(p): return -1
    f=cv2.imread(p,cv2.IMREAD_REDUCED_COLOR_2).astype(np.float32).max(-1); f[:70]=0; f[215:345,60:400]=0; f[325:372,280:690]=0; f[410:502,366:442]=0; h=f-cv2.GaussianBlur(f,(0,0),5); return int(((h>35)&(f>200)).sum())
for k in sys.argv[1:] or EVE:
    a,b=EVE[k]
    with ThreadPoolExecutor(3) as e: v=list(e.map(g,range(a,b)))
    print(k,' '.join(f'{F}:{x}' for F,x in zip(range(a,b,4),v[::4])),flush=True)
