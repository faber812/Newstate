"""Triangles from a grid of points, drawn with a depth buffer (numba, one core).  A grid is (h,w,3) world points + ok (h,w) + tex: where each point sits in its picture (u,v)."""
import numpy as np,cv2
from numba import njit
@njit(cache=True,fastmath=True)
def raster(X,Y,Z,U,V,ok,W,H,zb,ub,vb,jump,wrap):
    """X,Y screen positions, Z distance (bigger = farther), U,V picture positions; quads whose corners differ in distance more than `jump` times are left out (an edge, not a surface)"""
    h,w=X.shape
    for j in range(h-1):
        for i in range(w-1):
            if not(ok[j,i] and ok[j,i+1] and ok[j+1,i] and ok[j+1,i+1]): continue
            z0,z1,z2,z3=Z[j,i],Z[j,i+1],Z[j+1,i],Z[j+1,i+1]; lo=min(z0,z1,z2,z3); hi=max(z0,z1,z2,z3)
            if lo<=0.02 or hi>lo*jump: continue
            for t in range(2):
                if t==0: a=(j,i); b=(j,i+1); c=(j+1,i)
                else: a=(j,i+1); b=(j+1,i+1); c=(j+1,i)
                xa,ya,xb,yb,xc,yc=X[a],Y[a],X[b],Y[b],X[c],Y[c]
                if wrap>0 and (abs(xa-xb)>wrap or abs(xa-xc)>wrap or abs(xb-xc)>wrap): continue
                x0=max(0,int(np.ceil(min(xa,xb,xc)-.5))); x1=min(W-1,int(np.floor(max(xa,xb,xc)-.5))); y0=max(0,int(np.ceil(min(ya,yb,yc)-.5))); y1=min(H-1,int(np.floor(max(ya,yb,yc)-.5)))
                if x1<x0 or y1<y0: continue
                d=(xb-xa)*(yc-ya)-(xc-xa)*(yb-ya)
                if abs(d)<1e-9: continue
                d=1/d; ia,ib,ic=1/Z[a],1/Z[b],1/Z[c]
                for y in range(y0,y1+1):
                    for x in range(x0,x1+1):
                        px,py=x+.5,y+.5; l1=((px-xa)*(yc-ya)-(xc-xa)*(py-ya))*d; l2=((xb-xa)*(py-ya)-(px-xa)*(yb-ya))*d; l0=1-l1-l2
                        if l0<-1e-4 or l1<-1e-4 or l2<-1e-4: continue
                        q=l0*ia+l1*ib+l2*ic
                        if q>zb[y,x]: zb[y,x]=q; ub[y,x]=(l0*U[a]*ia+l1*U[b]*ib+l2*U[c]*ic)/q; vb[y,x]=(l0*V[a]*ia+l1*V[b]*ib+l2*V[c]*ic)/q
def draw(P,ok,UV,C,R,f,W=1920,H=1080,ry=1080/884,jump=1.25,cx=None,cy=None):
    """-> inverse distance (0 = nothing), picture positions u,v"""
    q=((P-C.astype(np.float32))@R.T.astype(np.float32)).astype(np.float32); z=q[...,2]; s=W/1920; zz=np.where(z>.05,z,np.nan); X=(W/2 if cx is None else cx)+f*s*q[...,0]/zz; Y=(H/2 if cy is None else cy)+f*ry*H/1080*q[...,1]/zz
    zb=np.zeros((H,W),np.float32); ub=np.zeros((H,W),np.float32); vb=np.zeros((H,W),np.float32); raster(np.nan_to_num(X,nan=-1e6),np.nan_to_num(Y,nan=-1e6),np.nan_to_num(z,nan=-1),UV[...,0],UV[...,1],ok&(z>.05),W,H,zb,ub,vb,jump,0.); return zb,ub,vb
def grid(inv,C,R,f,W=1920,H=1080,ry=1080/884):
    """world points of a picture whose inverse distance is inv (h,w)"""
    h,w=inv.shape; u=(np.arange(w)+.5)*W/w; v=(np.arange(h)+.5)*H/h; u,v=np.meshgrid(u,v); z=1/np.maximum(inv,1e-4); c=np.stack([(u-W/2)/f*z,(v-H/2)/(f*ry)*z,z],-1); return (c@R+C).astype(np.float32),np.stack([u-.5,v-.5],-1).astype(np.float32)
