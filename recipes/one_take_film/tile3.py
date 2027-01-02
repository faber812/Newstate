"""The tile grid of the bunker from its seams.  World: 1 = one tile, thick seams at even numbers, X across the corridor, Y along it, floor at 0.
python tile3.py lens k k k | track p   -> trk/tile.npz (yaw, pitch, x, y, height per frame)"""
import sys,os,time,cv2,numpy as np; sys.path[:0]=['projects/bad05','.']
from sheet import rd
from tile2 import planefit,RY,W2,H2,P
from tile0 import vp
A0,A1=5088,5417; F0=985.
BX=[(0,0,1920,86),(140,445,690,505),(140,525,690,580),(140,605,690,660),(60,520,330,660),(150,650,262,760),(560,655,1360,745),(560,530,1030,1080),(1160,570,1470,670),(900,820,1240,1030),(440,930,560,1040),(120,990,1030,1080),(1290,910,1500,1040),(1590,390,1680,530),(1690,530,1790,640),(1830,100,1900,400),(1650,960,1800,1070),(1040,480,1140,580),(900,490,1020,620),(1210,380,1350,570)]
M0=np.ones((1080,1920),np.uint8)
for x0,y0,x1,y1 in BX: M0[y0:y1,x0:x1]=0
MH=cv2.resize(M0,(W2,H2),interpolation=cv2.INTER_NEAREST); LOW=MH&(np.mgrid[0:H2,0:W2][0]>200)
def wrd(u,v,p,F=F0):
    yaw,pitch,cx,cy,h=p; x=(u-960)/F; y=(v-540)/(F*RY); c,s=np.cos(pitch),np.sin(pitch); Yc=c-y*s; Zc=y*c+s; cw,sw=np.cos(yaw),np.sin(yaw); t=h/np.where(Zc>1e-4,Zc,1e-4); return cx+(x*cw+Yc*sw)*t,cy+(-x*sw+Yc*cw)*t,t
def floorm(k):
    d=np.load(P+f'dp/{k}.npy').astype(np.float32); q,n=planefit(d,LOW); yy,xx=np.mgrid[0:H2,0:W2]; f=q[0]*(xx/480.-1)+q[1]*(yy/270.-1)+q[2]; return cv2.erode(((np.abs(d-f)<.022)&(f>.03)).astype(np.uint8),np.ones((3,3),np.uint8))&MH
_L=cv2.createLineSegmentDetector(0)
def lines(f,m,lo=22):
    g=cv2.cvtColor(f,cv2.COLOR_BGR2GRAY); L=np.asarray(_L.detect(g)[0]).reshape(-1,4); l=np.hypot(L[:,2]-L[:,0],L[:,3]-L[:,1]); ok=l>lo
    for a in (0,.5,1): x=(L[:,0]*(1-a)+L[:,2]*a)/2; y=(L[:,1]*(1-a)+L[:,3]*a)/2; ok&=m[y.astype(int).clip(0,H2-1),x.astype(int).clip(0,W2-1)]>0
    return L[ok],l[ok]
def resid(L,l,p,F,far=14.):
    """distance of the seam pieces to the nearest whole number, in points of the picture"""
    X0,Y0,t0=wrd(L[:,0],L[:,1],p,F); X1,Y1,t1=wrd(L[:,2],L[:,3],p,F); dx,dy=X1-X0,Y1-Y0; a=np.abs(dx)<.16*np.abs(dy); b=np.abs(dy)<.16*np.abs(dx); o=(t0<far)&(t1<far); r=[];w=[]; c=[]
    for q,(u0,u1) in ((a,(X0,X1)),(b,(Y0,Y1))):
        q=q&o; n=np.round((u0+u1)/2)[q]; r+=[(u0[q]-n)*F/t0[q],(u1[q]-n)*F/t1[q]]; w+=[np.sqrt(l[q])]*2; c+=[n,n]
    return np.concatenate(r),np.concatenate(w),(int((a&o).sum()),int((b&o).sum())),np.concatenate(c)
def fit(L,l,p,F=F0,it=12,c=2.,far=14.,free=5):
    p=np.array(p,float); e=np.array([1e-5,1e-5,1e-4,1e-4,1e-4])
    for n in range(it):
        r,w,k,g=resid(L,l,p,F,far)
        if len(r)<12: return p,99,k
        J=[]
        X0,Y0,t0=wrd(L[:,0],L[:,1],p,F)
        # the same pieces and the same whole numbers, other cameras
        def val(pp):
            X0,Y0,t0=wrd(L[:,0],L[:,1],pp,F); X1,Y1,t1=wrd(L[:,2],L[:,3],pp,F); return X0,Y0,t0,X1,Y1,t1
        A=val(p); dx,dy=A[3]-A[0],A[4]-A[1]; a=np.abs(dx)<.16*np.abs(dy); b=np.abs(dy)<.16*np.abs(dx); o=(A[2]<far)&(A[5]<far); ia,ib=a&o,b&o; na,nb=np.round((A[0]+A[3])/2)[ia],np.round((A[1]+A[4])/2)[ib]; ta0,ta1,tb0,tb1=A[2][ia],A[5][ia],A[2][ib],A[5][ib]
        def rr(pp): B=val(pp); return np.concatenate([(B[0][ia]-na)*F/ta0,(B[3][ia]-na)*F/ta1,(B[1][ib]-nb)*F/tb0,(B[4][ib]-nb)*F/tb1])
        for j in range(5): q=p.copy(); q[j]+=e[j]; J.append((rr(q)-r)/e[j])
        J=np.stack(J,1); cc=c*(3 if n<4 else 1); W=w**2/(1+(r/cc)**2)**2; H=(J*W[:,None]).T@J; H[np.diag_indices(5)]*=1+1e-6; d=-np.linalg.solve(H,(J*W[:,None]).T@r); p=p+d
        if np.abs(d).max()<1e-7: break
    r,w,k,g=resid(L,l,p,F,far); return p,float(np.sqrt((w**2*np.minimum(r**2,36)).sum()/(w**2).sum())),k
def start(f,m,F=F0):
    """camera of one frame from nothing: vanishing point, then tile size and phase by search"""
    L,l=lines(f,m,28); p1,ok,s=vp(L,l,box=lambda q:-500<q[1]<540 and -1500<q[0]<3000,it=3000); pitch=np.arctan(-(p1[1]-540)/(F*RY)); yaw=-np.arctan((p1[0]-960)/F*np.cos(pitch)); best=None
    for h in np.arange(1.7,2.9,.02):
        q=np.array([yaw,pitch,0,0,h]); X0,Y0,t0=wrd(L[:,0],L[:,1],q,F); X1,Y1,t1=wrd(L[:,2],L[:,3],q,F); dx,dy=X1-X0,Y1-Y0; a=(np.abs(dx)<.1*np.abs(dy))&(t0<12)&(t1<12); b=(np.abs(dy)<.1*np.abs(dx))&(t0<12)&(t1<12); z=0; ph=[]
        for o,u,t in ((a,(X0+X1)/2,(t0+t1)/2),(b,(Y0+Y1)/2,(t0+t1)/2)): c=(l[o]*np.exp(2j*np.pi*u[o])).sum(); z+=abs(c); ph.append(np.angle(c)/(2*np.pi))
        if best is None or z>best[0]: best=(z,h,ph)
    z,h,ph=best; return fit(L,l,[yaw,pitch,-ph[0],-ph[1],h],F,20),L,l
def draw(f,p,F=F0,far=16):
    f=f.copy(); yaw,pitch,cx,cy,h=p; from tile2 import image
    import tile2; tile2.F=F
    for ax in (0,1):
        for n in range(-16,17):
            q=n+np.round(p[2+ax]); a=np.linspace(-18,18,900)+p[3-ax]; X,Y=(np.full_like(a,q),a) if ax==0 else (a,np.full_like(a,q)); u,v,z=image(X,Y,0.,p); ok=np.isfinite(u)&(z>.6)&(z<far); i=np.flatnonzero(ok)
            if len(i)<2: continue
            pts=np.stack([u[i],v[i]],1); 
            for s in np.split(np.arange(len(i)),np.flatnonzero(np.diff(i)>1)+1):
                if len(s)>1: cv2.polylines(f,[np.round(np.clip(pts[s],-9000,9000)*8).astype(np.int32).reshape(-1,1,2)],False,(0,255,255) if int(q)%2==0 else (0,230,0),1,cv2.LINE_AA,3)
    return f
if __name__=='__main__':
    if sys.argv[1]=='lens':
        D=[]
        for k in map(int,sys.argv[2:]): f=[x for _,x in rd(k,k+1,1,1920,1080)][0]; D.append((k,f,floorm(k)))
        for F in (945,965,985,1005,1025):
            R=[start(f,m,F)[0] for k,f,m in D]; print(F,'mean %.2f'%np.mean([r[1] for r in R]),[(np.degrees(r[0][:2]).round(2).tolist(),r[0][2:].round(3).tolist(),round(r[1],2),r[2]) for r in R],flush=True)
        O=[draw(f,start(f,m)[0][0]) for k,f,m in D]; cv2.imwrite(P+'tmp/dbg.jpg',cv2.resize(np.vstack([np.hstack(O[i:i+2]) for i in range(0,len(O)//2*2,2)]),None,fx=.667,fy=.667,interpolation=cv2.INTER_AREA),[1,90])
