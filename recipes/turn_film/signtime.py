"""When every letter comes out of the hill and goes back.  up(row,j,n,i) -> share of the letter above the ground (can go a little over 1)"""
from math import exp,cos,pi
B0,BEAT=127.70,44.302
RED=(250,38,62)
def F(u): return B0+BEAT*u
def rise(t):
    """frames since the start -> 0..1: seven frames up, a small swing after it"""
    if t<=0: return 0.
    k=6.5
    if t<k: s=t/k; return 1.045*(1-(1-s)**2.2)
    t-=k; return 1+.045*exp(-t/5.)*cos(t*2*pi/13)
def fall(t):
    if t<=0: return 1.
    s=min(t/7.,1); return 1-s**1.8
IN=dict(thanks=(55,.7),watch=(56,.65),nick=(58,1.),follow=(60,.7)); OUT=dict(thanks=(57.58,.25),watch=(57.62,.25))
def up(row,j,n,i):
    u0,w=IN[row]; t=i-(F(u0)+BEAT*w*j/max(n-1,1)); v=rise(t)
    if row in OUT: u1,w=OUT[row]; v*=fall(i-(F(u1)+BEAT*w*j/max(n-1,1)))
    return v if v>1e-3 else 0.
