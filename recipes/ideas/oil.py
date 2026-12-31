"""A frame of the game as an oil painting: strokes from broad to fine, laid along the shapes, with the relief of the paint.
paint(bgr uint8) -> bgr uint8, height float 0..1"""
import cv2,numpy as np
from numba import njit
def stamps(n=14,L=256,B=64,seed=3):
    """brush marks: how much paint lies there and how high the bristles left it"""
    r=np.random.default_rng(seed); A=[];H=[]; u=np.linspace(-1,1,L)[None]; v=np.linspace(-1,1,B)[:,None]
    for k in range(n):
        s=cv2.GaussianBlur(r.normal(0,1,(B,L)).astype(np.float32),(0,0),sigmaX=46,sigmaY=.9); s/=s.std(); f=cv2.GaussianBlur(r.normal(0,1,(B,L)).astype(np.float32),(0,0),sigmaX=18,sigmaY=.7); f/=f.std()
        e0=-.86+.10*cv2.GaussianBlur(r.normal(0,1,(B,1)).astype(np.float32),(0,0),2.2)*3; e1=.80+.16*cv2.GaussianBlur(r.normal(0,1,(B,1)).astype(np.float32),(0,0),1.6)*3
        a=np.clip((u-e0)/.07,0,1)*np.clip((e1-u)/.16,0,1)*np.clip((1-np.abs(v))/.16,0,1); dry=np.clip((u+.1)/1.1,0,1); a=a*np.clip(1.15-dry*np.clip(.55+.5*s,0,1.2),0,1); A.append(a.astype(np.float32))
        h=.52+.20*s+.10*f+.30*np.clip((np.abs(v)-.62)/.3,0,1)*np.clip((1-np.abs(v))/.10,0,1)+.22*np.exp(-((u-.70)/.14)**2); H.append(np.clip(h,0,1.3).astype(np.float32))
    return np.stack(A),np.stack(H)
@njit(fastmath=True,cache=True)
def lay(C,Z,A,Hh,X,Y,T,W2,L2,Q,K,op):
    H,W=Z.shape; B,L=A.shape[1],A.shape[2]
    for i in range(len(X)):
        c,s=np.cos(T[i]),np.sin(T[i]); w,l=W2[i],L2[i]; ex=abs(c)*l+abs(s)*w; ey=abs(s)*l+abs(c)*w; k=K[i]
        for y in range(max(int(Y[i]-ey),0),min(int(Y[i]+ey)+2,H)):
            for x in range(max(int(X[i]-ex),0),min(int(X[i]+ex)+2,W)):
                dx=x-X[i]; dy=y-Y[i]; u=(dx*c+dy*s)/l; v=(-dx*s+dy*c)/w
                if abs(u)>=1 or abs(v)>=1: continue
                b=int((v*.5+.5)*(B-1)); a_=int((u*.5+.5)*(L-1)); a=A[k,b,a_]*op
                if a<=.01: continue
                h=Hh[k,b,a_]; m=.90+.20*(h-.5)
                C[y,x,0]+=(Q[i,0]*m-C[y,x,0])*a; C[y,x,1]+=(Q[i,1]*m-C[y,x,1])*a; C[y,x,2]+=(Q[i,2]*m-C[y,x,2])*a; Z[y,x]=Z[y,x]*(1-a)+(Z[y,x]*.35+h*(.35+.65*min(w/20.,1.)))*a
def paint(im,sizes=(44,24,13,7),seed=5,detail=1.,sat=1.18,mask=None):
    r=np.random.default_rng(seed); I=im.astype(np.float32)/255; H,W=I.shape[:2]; g=I.mean(2,keepdims=True); I=np.clip(g+(I-g)*sat,0,1); A,Hh=stamps(); C=cv2.GaussianBlur(I,(0,0),30)*.92; Z=np.full((H,W),.25,np.float32)
    n1=cv2.GaussianBlur(r.normal(0,1,(H//8,W//8)).astype(np.float32),(0,0),14); n1=cv2.resize(n1/n1.std(),(W,H))
    for li,w in enumerate(sizes):
        ref=cv2.GaussianBlur(I,(0,0),max(w/3.6,.8)); G=cv2.GaussianBlur(I.mean(2),(0,0),max(w/5,1.)); gx=cv2.Sobel(G,cv2.CV_32F,1,0,ksize=3); gy=cv2.Sobel(G,cv2.CV_32F,0,1,ksize=3); q=max(w*.7,4.); a,b,c=[cv2.GaussianBlur(v,(0,0),q) for v in (gx*gx,gy*gy,gx*gy)]; th=.5*np.arctan2(2*c,a-b)+np.pi/2; co=np.sqrt((a-b)**2+4*c*c)/(a+b+2e-5); th=np.where(co>.25,th,.25*n1+.15)
        st=w*.50; ys,xs=np.mgrid[st/2:H:st,st/2:W:st]; xs=(xs+r.uniform(-.5,.5,xs.shape)*st).ravel(); ys=(ys+r.uniform(-.5,.5,ys.shape)*st).ravel(); xi=np.clip(xs,0,W-1).astype(int); yi=np.clip(ys,0,H-1).astype(int)
        if li:
            d=np.abs(C-ref).sum(2); d=cv2.blur(d,(int(w)|1,int(w)|1)); lv=cv2.blur(np.sqrt(gx*gx+gy*gy),(int(w)|1,int(w)|1)); keep=(d[yi,xi]>(.085 if li==1 else .10)/detail)|(lv[yi,xi]>.055/detail)
            if mask is not None: keep|=mask[yi,xi]>.5
            xs,ys,xi,yi=xs[keep],ys[keep],xi[keep],yi[keep]
        o=r.permutation(len(xs)); xs,ys,xi,yi=xs[o],ys[o],xi[o],yi[o]; n=len(xs); col=ref[yi,xi]*(1+r.normal(0,.045,(n,1)))+r.normal(0,.014,(n,3)); k=co[yi,xi]
        lay(C,Z,A,Hh,xs.astype(np.float32),ys.astype(np.float32),(th[yi,xi]+r.normal(0,.13,n)).astype(np.float32),(w*.5*r.uniform(.8,1.25,n)).astype(np.float32),(w*.5*r.uniform(2.4,4.2,n)*(.75+.5*k)).astype(np.float32),np.clip(col,0,1.05).astype(np.float32),r.integers(0,len(A),n),.93)
    return (np.clip(C,0,1)*255).astype(np.uint8),Z
def light(c,z,a=.55,s=.20):
    """the relief under a lamp from the upper left, for use without 3D"""
    z=cv2.GaussianBlur(z,(0,0),.8); gx=cv2.Sobel(z,cv2.CV_32F,1,0)*1.6; gy=cv2.Sobel(z,cv2.CV_32F,0,1)*1.6; k=1/np.sqrt(gx*gx+gy*gy+1); l=(-(-gx)*-.45+(-gy)*-.62+.64)*k; l=(gx*.45*-1+gy*.62*-1+.64)*k/.64; sp=np.clip((gx*.34*-1+gy*.46*-1+.82)*k,0,1)**40; x=c.astype(np.float32)/255*(1+a*(l[...,None]-1))+s*(sp[...,None]-.03); return (np.clip(x,0,1)*255).astype(np.uint8)
