"""Time stands still on kill 2: film frames 1900..2032.
st_go.py sheet out.jpg cols width i... | part k n [redo] -> pc/f/%05d.png"""
import sys,os,cv2,numpy as np; sys.path[:0]=['projects/edit04','.']
import st_scene as Q
from st_scene import Scene,look,C6,R6,F6,ZS,RY,W,H
from st_ground import dz4,hud
from wallgeo import live4k
import zone
T0,TR,T1,T2,TB,T3=1903,1917,1944,1988,2019,2033
E_=np.array([3.85,27.99,ZS]); DIR=R6[2]
yaw6=np.degrees(np.arctan2(DIR[0],DIR[1])); pit6=np.degrees(np.arcsin(DIR[2])); R0=look(yaw6,pit6); rol6=np.degrees(np.arctan2(R6[0]@R0[1],R6[0]@R0[0]))
def orbit(u):
    th=np.radians(40+11.5*u); r=13.1-1.5*u; return E_+np.array([-r*np.sin(th),-r*np.cos(th),0])+np.array([0,0,1.6-.4*u]),43.2+5.0*u,4.4-.3*u,1800.+60*u
def bez(P,t): a=1-t; return a**3*P[0]+3*a*a*t*P[1]+3*a*t*t*P[2]+t**3*P[3]
def herm(t,m0,m1): return (t**3-2*t*t+t)*m0+(-2*t**3+3*t*t)+(t**3-t*t)*m1
def pose(t):
    """(C,R,f,turn) at film time t (frames, may be a fraction)"""
    far=C6+DIR*.55
    if t<=T0 or t>=T3: return C6,R6,F6,0.
    if t<=TR or t>=TB: u=(t-T0)/(TR-T0) if t<=TR else (T3-t)/(T3-TB); return C6+DIR*.55*u**2.6,R6,F6,0.
    if T1<=t<=T2: u=(t-T1)/(T2-T1); C,y,p,f=orbit(u); return C,look(y,p),f,1.
    out=t<T1; u=(t-TR)/(T1-TR) if out else (TB-t)/(TB-T2); L=(T1-TR) if out else (TB-T2); e=0. if out else 1.; d=(1e-3 if out else -1e-3); Ch,yh,ph,fh=orbit(e); Cd=(orbit(e+d)[0]-orbit(e)[0])/d/(T2-T1)*L*(1 if out else -1); yd=5.0/(T2-T1)*L*(1 if out else -1); tan=Cd; P=[far,far+DIR*6.5,Ch-np.array([1.2,4.2,-1.1]) if out else Ch-np.array([.3,4.6,-1.3]),Ch]
    k=.55*2.6/(T0 and 14)*L/(3*6.5); tau=herm(u,k,np.linalg.norm(tan)/(3*np.linalg.norm(P[3]-P[2]))); C=bez(P,tau); q=herm(np.clip(u*1.0,0,1),0.,0.); y=yaw6+(yh-yaw6)*q+yd*(u**3-u*u)*1.; p=pit6+(ph-pit6)*herm(np.clip(u*1.05,0,1),0,0); f=F6+(fh-F6)*q; r=rol6*(1-q)+(0. if 0 else -5.5*np.sin(np.pi*u)**2*(1 if out else -1)); return C,look(y,p,r),f,float(np.clip(q*1.2,0,1))
def gunscale(t): u=(t-1904)/14. if t<1960 else (2032-t)/13.; return 1+10.5*max(0.,u)**3.6
class Gun:
    def __init__(s):
        f,_=dz4(live4k(686)); z=np.load('projects/edit04/cl/tc_zone.npz'); T=hud(); bad=cv2.dilate((T<.93).astype(np.uint8),np.ones((5,5),np.uint8)); x0,y0,x1,y1=760,330,1240,1080; c=cv2.resize(f,(W,H),interpolation=cv2.INTER_AREA)[y0:y1,x0:x1]; b=((bad>0)&(T<.86)).astype(np.uint8)[y0:y1,x0:x1]; b[:470]=0
        out=[(198,68),(216,108),(209,139),(244,136),(250,124),(259,112),(271,124),(284,112),(299,96),(313,112),(328,125),(341,113),(356,136),(384,139),(383,116),(397,65),(403,100),(406,118),(431,150),(447,250),(423,253),(419,240),(409,290),(401,334),(405,350),(416,374),(426,400),(430,470),(441,497),(443,344),(463,342),(464,520),(472,536),(446,560),(464,640),(480,690),(546,700),(552,790),(219,790),(219,560),(205,535),(176,520),(160,505),(138,500),(136,345),(153,345),(157,498),(175,498),(176,400),(200,374),(199,350),(216,344),(196,300),(184,240),(178,262),(154,259),(157,215),(171,155),(199,125)]
        inn=[(217.5,146),(382,144),(400,200),(401,240),(392.5,292.5),(380,332),(224,332),(207.5,285),(201,242.5),(202.5,200)]
        k=2; h,w=(y1-y0)*k,(x1-x0)*k; im=cv2.resize(f[y0*2:y1*2,x0*2:x1*2],(w,h)) if k!=2 else f[y0*2:y1*2,x0*2:x1*2].copy(); hb=cv2.resize(b,(w,h),interpolation=cv2.INTER_NEAREST); im=cv2.inpaint(im,cv2.dilate(hb,np.ones((5,5),np.uint8)),7,cv2.INPAINT_TELEA); P=lambda L:np.int32([((660+x-x0)*k*16,(300+y-y0)*k*16) for x,y in L]); m=np.zeros((h,w),np.uint8); cv2.fillPoly(m,[P(out)],255,cv2.LINE_AA,4); cv2.fillPoly(m,[P(inn)],0,cv2.LINE_AA,4); m=cv2.GaussianBlur(m,(0,0),1.); s.t=np.dstack([im.astype(np.float32)*(m[...,None]/255.),m.astype(np.float32)]); s.k=k; s.o=(x0,y0)
    def draw(s,o,sc,w,h,al=1.):
        q=w/W; cx,cy=960,540; a=sc/s.k*q; tx=(cx+(s.o[0]-cx)*sc)*q; ty=(cy+(s.o[1]-cy)*sc)*q; t=s.t; sig=min(9.,(sc-1)*1.1)*q; 
        if sc>1.05: t=cv2.GaussianBlur(t,(0,0),max(.3,sig/max(a,1e-3)*.6)) if sig/max(a,1e-3)*.6<12 else cv2.GaussianBlur(t,(0,0),12)
        c=cv2.warpAffine(t,np.float32([[a,0,tx+a*.5-.5],[0,a,ty+a*.5-.5]]),(w,h),flags=cv2.INTER_AREA if a<1 else cv2.INTER_LINEAR); z=c[...,3:]/255*al; return o*(1-z)+c[...,:3]*al
_s={}
def parts():
    if not _s:
        cv2.setNumThreads(1); _s['S']=Scene(); _s['G']=Gun(); L=cv2.resize(live4k(686),(W,H),interpolation=cv2.INTER_AREA).astype(np.float32); _s['L']=L; _s['V']=zone.veil(cv2.resize(live4k(686),(W,H),interpolation=cv2.INTER_AREA)).astype(np.float32)
    return _s
def flow(t):
    """largest move on the screen between two frames (pixels), of the man, the road and the fire"""
    m=0
    a,b=pose(t-.5),pose(t+.5)
    for X in (E_,np.array([-1.,24.,ZS]),np.array([2.,18.,ZS]),np.array([20.,45.,ZS+5])):
        p=[]
        for C,R,f,_ in (a,b):
            q=R@(X-C)
            if q[2]<1.5: break
            p.append((f*q[0]/q[2],f*RY*q[1]/q[2]))
        if len(p)==2 and max(abs(p[0][0]),abs(p[1][0]))<1300: m=max(m,np.hypot(p[0][0]-p[1][0],p[0][1]-p[1][1]))
    return m
def pic(i,w=W,fast=False):
    _=parts(); S,G,L,V=_['S'],_['G'],_['L'],_['V']
    if i<=T0 or i>=T3: return L if w==W else cv2.resize(L,(w,w*9//16),interpolation=cv2.INTER_AREA)
    m=flow(i); sh=.42; n=1 if fast else int(np.clip(np.ceil(m*sh/7.),1,12)); r=w if n<=5 else w*2//3; r-=r%2; h=r*9//16; acc=0
    for j in range(n):
        t=i+((j+.5)/n-.5)*sh; C,R,f,tn=pose(t); o=S.view(C,R,f,r,h,turn=tn,light=1. if T1-25<i<T2+22 else float(np.clip(min((t-T0)/12,(T3-t)/12),0,1)),bits=1. if T1-25<i<T2+22 else float(np.clip(min((t-T0)/10,(T3-t)/10),0,1))); acc=acc+o
    o=acc/n
    if r!=w: o=cv2.resize(o,(w,w*9//16),interpolation=cv2.INTER_CUBIC)
    h=w*9//16; kv=float(np.clip(min(1-(i-T0)/16.,1) if i<1960 else 1-(T3-i)/16.,0,1))
    if kv>0: a=(cv2.resize(V,(w,h))*kv)[...,None]; o=o*(1-a)+zone.V*a
    sc=gunscale(i)
    if sc<11 and (i<TR+4 or i>TB-4):
        ng=1 if fast else int(np.clip((gunscale(i+.2)-gunscale(i-.2) if i<1960 else gunscale(i-.2)-gunscale(i+.2))*900/8,1,14)); z=0
        for j in range(ng): z=z+G.draw(o,gunscale(i+((j+.5)/ng-.5)*sh),w,h)
        o=z/ng
    gk=float(np.clip(min((i-T0-4)/16.,(T3-4-i)/16.),0,1)); gk=gk*gk*(3-2*gk)
    if gk>0: y=o/255.; y=np.clip(y*1.13,0,None); y=y+.10*y*(1-np.clip(y,0,1))*(2*np.clip(y,0,1)-.55); m_=y.mean(2,keepdims=True); y=m_+(y-m_)*1.10; y=np.where(y>.9,.9+.1*np.tanh((y-.9)/.1),y); o=o*(1-gk)+y*255.*gk
    b=float(np.clip((i-T0)/5. if i<1960 else (T3-i)/5.,0,1)); b=b*b*(3-2*b)
    if b<1: o=o*b+(L if w==W else cv2.resize(L,(w,h),interpolation=cv2.INTER_AREA))*(1-b)
    return o
if __name__=='__main__':
    if sys.argv[1]=='sheet':
        out,cols,w=sys.argv[2],int(sys.argv[3]),int(sys.argv[4]); ids=[]
        for a in sys.argv[5:]: ids+=[int(a)] if ':' not in a else list(range(*map(int,a.split(':'))))
        O=[]
        for i in ids: o=np.clip(pic(i,960 if w<=960 else W,fast='FAST' in os.environ),0,255).astype(np.uint8); o=cv2.resize(o,(w,w*9//16),interpolation=cv2.INTER_AREA); cv2.putText(o,'%d'%i,(8,24),0,.7,(0,255,255),2); O.append(o)
        while len(O)%cols: O.append(O[0]*0)
        cv2.imwrite(out,np.vstack([np.hstack(O[j:j+cols]) for j in range(0,len(O),cols)]),[1,88])
    elif sys.argv[1]=='speed':
        for i in range(T0,T3+1,2): C,R,f,tn=pose(i); print(i,(C-[0,0,ZS]).round(2),'yaw %.1f pitch %.1f f %.0f turn %.2f'%(np.degrees(np.arctan2(R[2][0],R[2][1])),np.degrees(np.arcsin(R[2][2])),f,tn),'flow %.0f'%flow(i),'gun %.2f'%gunscale(i))
    else:
        k,n=int(sys.argv[2]),int(sys.argv[3]); import time; t0=time.time()
        for i in range(1900+k,T3,n):
            p='projects/edit04/pc/f/%05d.png'%i
            if os.path.exists(p) and 'redo' not in sys.argv: continue
            o=pic(i); d=np.random.default_rng(i).uniform(-.5,.5,o.shape[:2])[...,None]; cv2.imwrite(p+'.tmp.png',np.clip(o+d+.5,0,255).astype(np.uint8),[cv2.IMWRITE_PNG_COMPRESSION,1]); os.replace(p+'.tmp.png',p); print(i,'%.0f s'%(time.time()-t0),flush=True)
