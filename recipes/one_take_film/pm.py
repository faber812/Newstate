"""Fill holes with real texture from around them (patch search, coarse to fine).  from pm import patch"""
import cv2,numpy as np,numba as nb
@nb.njit(cache=True,fastmath=True)
def dist(I,M,ax,ay,bx,by,r,best):
    s=0.
    for j in range(-r,r+1):
        for i in range(-r,r+1):
            if M[by+j,bx+i]: return 1e18
            w=1. if M[ay+j,ax+i]==0 else .45
            for c in range(3): d=I[ay+j,ax+i,c]-I[by+j,bx+i,c]; s+=w*d*d
        if s>best: return 1e18
    return s
@nb.njit(cache=True,fastmath=True)
def em(I,M,H,N,r,rad,it,seed):
    """I picture (holes hold a guess), M hole, H pixels whose patch touches a hole, N nearest patch of each"""
    np.random.seed(seed); h,w=M.shape; D=np.full((h,w),1e18)
    for y in range(r,h-r):
        for x in range(r,w-r):
            if H[y,x]:
                bx,by=N[y,x,0],N[y,x,1]; D[y,x]=dist(I,M,x,y,bx,by,r,1e18) if (r<=bx<w-r and r<=by<h-r) else 1e18
                k=0
                while D[y,x]>=1e18 and k<60:
                    k+=1; bx=min(max(x+np.random.randint(-rad,rad+1),r),w-r-1); by=min(max(y+np.random.randint(-rad,rad+1),r),h-r-1); d=dist(I,M,x,y,bx,by,r,1e18)
                    if d<1e18: D[y,x]=d; N[y,x,0]=bx; N[y,x,1]=by
    for t in range(it):
        s=1 if t%2==0 else -1; ys=range(r,h-r) if s==1 else range(h-r-1,r-1,-1)
        for y in ys:
            xs=range(r,w-r) if s==1 else range(w-r-1,r-1,-1)
            for x in xs:
                if not H[y,x]: continue
                b=D[y,x]
                for q in range(2):
                    px,py=(x-s,y) if q==0 else (x,y-s)
                    if H[py,px]:
                        bx=N[py,px,0]+(x-px); by=N[py,px,1]+(y-py)
                        if r<=bx<w-r and r<=by<h-r:
                            d=dist(I,M,x,y,bx,by,r,b)
                            if d<b: b=d; N[y,x,0]=bx; N[y,x,1]=by
                R=rad
                while R>=1:
                    bx=N[y,x,0]+np.random.randint(-R,R+1); by=N[y,x,1]+np.random.randint(-R,R+1)
                    if r<=bx<w-r and r<=by<h-r and abs(bx-x)<=rad and abs(by-y)<=rad:
                        d=dist(I,M,x,y,bx,by,r,b)
                        if d<b: b=d; N[y,x,0]=bx; N[y,x,1]=by
                    R//=2
                D[y,x]=b
    return D
@nb.njit(cache=True,fastmath=True)
def vote(I,M,H,N,D,r,sharp):
    h,w=M.shape; O=I.copy()
    for y in range(h):
        for x in range(w):
            if not M[y,x]: continue
            s=np.zeros(3); W=0.
            for j in range(-r,r+1):
                for i in range(-r,r+1):
                    yy,xx=y+j,x+i
                    if yy<0 or xx<0 or yy>=h or xx>=w or not H[yy,xx] or D[yy,xx]>=1e18: continue
                    bx,by=N[yy,xx,0]-i,N[yy,xx,1]-j; g=np.exp(-D[yy,xx]/sharp)*(1. if i or j else 2.)+1e-9
                    for c in range(3): s[c]+=g*I[by,bx,c]
                    W+=g
            if W>0:
                for c in range(3): O[y,x,c]=s[c]/W
    return O
def smooth(img,bad):
    w=(bad==0).astype(np.float32); P=[(img*w[...,None],w)]
    while min(P[-1][1].shape)>6: a,b=P[-1]; P.append((cv2.pyrDown(a),cv2.pyrDown(b)))
    o=P[-1][0]/np.maximum(P[-1][1],1e-4)[...,None]
    for a,b in P[-2::-1]: u=cv2.resize(o,(a.shape[1],a.shape[0]),interpolation=cv2.INTER_LINEAR); g=np.clip(b*1.6,0,1)[...,None]; o=(a/np.maximum(b,1e-4)[...,None])*g+u*(1-g)
    return np.where((bad>0)[...,None],o,img).astype(np.float32)
def one(I,M,rad=90,r=3,F=None):
    """F: places that are neither hole nor source (somebody else's surface)"""
    th=cv2.distanceTransform(np.pad(M,1),cv2.DIST_L2,3).max(); L=int(np.clip(np.ceil(np.log2(max(th,1)/2.5)),0,4)); F=np.zeros_like(M) if F is None else F; I=smooth(I,((M>0)|(F>0)).astype(np.uint8)); N=None; out=None
    for l in range(L,-1,-1):
        k=1/2**l; h,w=max(8,int(round(M.shape[0]*k))),max(8,int(round(M.shape[1]*k))); m=(cv2.resize(M.astype(np.float32),(w,h),interpolation=cv2.INTER_AREA)>.02).astype(np.uint8) if l else M.copy(); wt=((M==0)&(F==0)).astype(np.float32)
        if l: J=cv2.resize(I*wt[...,None],(w,h),interpolation=cv2.INTER_AREA)/np.maximum(cv2.resize(wt,(w,h),interpolation=cv2.INTER_AREA),1e-3)[...,None]; fk=(cv2.resize(F.astype(np.float32),(w,h),interpolation=cv2.INTER_AREA)>.3).astype(np.uint8); J=smooth(J.astype(np.float32),((m>0)|(fk>0)).astype(np.uint8))
        else: J=I.copy(); fk=F
        H=cv2.dilate(m,np.ones((2*r+1,2*r+1),np.uint8)); H[:r]=0; H[-r:]=0; H[:,:r]=0; H[:,-r:]=0
        if N is None: N=np.stack(np.meshgrid(np.arange(w),np.arange(h)),-1).astype(np.int64); N+=np.random.RandomState(1).randint(-20,21,N.shape)
        else:
            u=cv2.resize(out,(w,h),interpolation=cv2.INTER_CUBIC); J[m>0]=u[m>0]; ph,pw=N.shape[:2]; gy=np.minimum((np.arange(h)*ph/h).astype(int),ph-1); gx=np.minimum((np.arange(w)*pw/w).astype(int),pw-1); N=np.stack([(N[gy][:,gx,0]*w/pw+np.arange(w)[None]%2).astype(np.int64),(N[gy][:,gx,1]*h/ph+np.arange(h)[:,None]%2).astype(np.int64)],-1)
        R=max(8,int(rad*k*(1 if l else .8))); n=4 if l else 2
        for e in range(n):
            D=em(J,m|fk*2,H,N,r,R,3 if l else 2,e+l*7); med=np.median(D[(H>0)&(D<1e18)]) if ((H>0)&(D<1e18)).any() else 1.; J=vote(J,m,H,N,D,r,max(med*.6,40.))
        out=J
    return out
def patch(img,bad,rad=90,pad=60):
    """img float/uint8 BGR, bad mask"""
    o=img.astype(np.float32).copy(); g=cv2.dilate(bad,np.ones((15,15),np.uint8)); n,lab,st,_=cv2.connectedComponentsWithStats(g); hh,ww=bad.shape
    for i in range(1,n):
        x,y,w,h,_=st[i]; p=pad+min(w,h)//2; x0,y0,x1,y1=max(0,x-p),max(0,y-p),min(ww,x+w+p),min(hh,y+h+p); q=slice(y0,y1),slice(x0,x1); M=bad[q].astype(np.uint8); mine=(lab[q]==i)&(M>0); r=one(o[q],M,rad); o[q]=np.where(mine[...,None],r,o[q])
    return o
