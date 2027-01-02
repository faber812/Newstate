"""Triangles from a grid, drawn with a depth buffer (numba, one core)."""
import numpy as np
from numba import njit
@njit(cache=True,fastmath=True)
def raster(X,Y,Z,U,V,ok,W,H,zb,ub,vb,jump):
    """X,Y screen positions, Z distance, U,V picture positions; quads whose corners differ in distance more than `jump` times are an edge, not a surface"""
    h,w=X.shape
    for j in range(h-1):
        for i in range(w-1):
            if not(ok[j,i] and ok[j,i+1] and ok[j+1,i] and ok[j+1,i+1]): continue
            z0,z1,z2,z3=Z[j,i],Z[j,i+1],Z[j+1,i],Z[j+1,i+1]; lo=min(z0,z1,z2,z3); hi=max(z0,z1,z2,z3)
            if lo<=0.01 or hi>lo*jump: continue
            x0_=min(X[j,i],X[j,i+1],X[j+1,i],X[j+1,i+1]); x1_=max(X[j,i],X[j,i+1],X[j+1,i],X[j+1,i+1]); y0_=min(Y[j,i],Y[j,i+1],Y[j+1,i],Y[j+1,i+1]); y1_=max(Y[j,i],Y[j,i+1],Y[j+1,i],Y[j+1,i+1])
            if x1_<0 or x0_>W or y1_<0 or y0_>H or x1_-x0_>W or y1_-y0_>H: continue
            for t in range(2):
                if t==0: a=(j,i); b=(j,i+1); c=(j+1,i)
                else: a=(j,i+1); b=(j+1,i+1); c=(j+1,i)
                xa,ya,xb,yb,xc,yc=X[a],Y[a],X[b],Y[b],X[c],Y[c]
                x0=max(0,int(np.ceil(min(xa,xb,xc)-.5))); x1=min(W-1,int(np.floor(max(xa,xb,xc)-.5))); y0=max(0,int(np.ceil(min(ya,yb,yc)-.5))); y1=min(H-1,int(np.floor(max(ya,yb,yc)-.5)))
                if x1<x0 or y1<y0: continue
                d=(xb-xa)*(yc-ya)-(xc-xa)*(yb-ya)
                if d<=1e-9: continue
                d=1/d; ia,ib,ic=1/Z[a],1/Z[b],1/Z[c]
                for y in range(y0,y1+1):
                    for x in range(x0,x1+1):
                        px,py=x+.5,y+.5; l1=((px-xa)*(yc-ya)-(xc-xa)*(py-ya))*d; l2=((xb-xa)*(py-ya)-(px-xa)*(yb-ya))*d; l0=1-l1-l2
                        if l0<-1e-4 or l1<-1e-4 or l2<-1e-4: continue
                        q=l0*ia+l1*ib+l2*ic
                        if q>zb[y,x]: zb[y,x]=q; ub[y,x]=(l0*U[a]*ia+l1*U[b]*ib+l2*U[c]*ic)/q; vb[y,x]=(l0*V[a]*ia+l1*V[b]*ib+l2*V[c]*ic)/q
