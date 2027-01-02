"""The bunker from above as walls and floor regions (in tiles): what part of the floor a camera sees."""
import numpy as np
from numba import njit
# solid blocks x0,x1,y0,y1 that hide everything behind them (full height)
SOLID=np.array([(-60,18.6,-9.,-4.15),(-14.,-1.52,.80,1.35),(3.37,12.6,.78,1.45),(13.6,14.74,2.9,20.)],np.float64)
# floor regions x0,x1,y0,y1 with the tiles of the bunker
FLOOR=np.array([(-60,22.3,-3.70,.79),(-13.6,3.37,.79,11.62),(3.37,13.6,1.45,11.62),(12.6,30.,.79,20.)],np.float64)
@njit(cache=True,fastmath=True)
def _hit(x0,y0,x1,y1,b):
    dx,dy=x1-x0,y1-y0; lo,hi=0.,1.
    if abs(dx)<1e-9:
        if x0<b[0] or x0>b[1]: return False
    else:
        a,c=(b[0]-x0)/dx,(b[1]-x0)/dx
        if a>c: a,c=c,a
        lo=max(lo,a); hi=min(hi,c)
    if abs(dy)<1e-9:
        if y0<b[2] or y0>b[3]: return False
    else:
        a,c=(b[2]-y0)/dy,(b[3]-y0)/dy
        if a>c: a,c=c,a
        lo=max(lo,a); hi=min(hi,c)
    return lo<hi-1e-6
@njit(cache=True,fastmath=True)
def seen(X,Y,t,cx,cy,S,F,far):
    """1 where the ray's floor point is bunker floor in plain sight"""
    o=np.zeros(X.shape,np.float32)
    for j in range(X.shape[0]):
        for i in range(X.shape[1]):
            if not (0<t[j,i]<far): continue
            x,y=X[j,i],Y[j,i]; ok=False
            for f in F:
                if f[0]<=x<=f[1] and f[2]<=y<=f[3]: ok=True; break
            if not ok: continue
            for b in S:
                if _hit(cx,cy,x,y,b): ok=False; break
            if ok: o[j,i]=1.
    return o
