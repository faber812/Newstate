"""Third kill: the front wall of the house falls outwards and the country opens.
python walls.py look out.jpg cols width i...   |   python walls.py part parts a b [redo] -> pc/f/<film frame>.png"""
import sys,os,cv2,numpy as np,numba as nb; sys.path[:0]=['projects/edit04','.']
from wallfit import G,px,RY,rotm
from place import Place
from sheet import rd
import json; CF=json.load(open('projects/edit04/cl/capfade.json')); CD=json.load(open('projects/edit04/cl/capdy.json'))
W,H=1920,1080; OFS=178; A0=824; HIT=837; SLAM=881; END=925      # live source frame = film frame + OFS
ss=lambda a,b,x:(lambda q:q*q*(3-2*q))(np.clip((np.asarray(x,float)-a)/(b-a),0,1))
HT=G.ZT-G.ZB
@nb.njit(cache=True,fastmath=True,inline='always')
def tex(I,x,y,o):
    h,w=I.shape[0],I.shape[1]; x=min(max(x,0.),w-1.001); y=min(max(y,0.),h-1.001); i=int(y); j=int(x); a=y-i; b=x-j
    for c in range(3): o[c]=(I[i,j,c]*(1-b)+I[i,j+1,c]*b)*(1-a)+(I[i+1,j,c]*(1-b)+I[i+1,j+1,c]*b)*a
@nb.njit(cache=True,fastmath=True)
def shoot(C,R,f,ry,th,opn,wall,op,val,ceil,side,floor,VR,CV,DV,ZT,ZB,TR,gI,gW,gV,lit,jx,jy,out,rm,w,h):
    st,ct=np.sin(th),np.cos(th); col=np.zeros(3); HT=ZT-ZB; PW=320.; PR=200.
    for v in range(h):
        for u in range(w):
            a=(u+jx-w/2)/f; b=(v+jy-h/2)/(f*ry); dx=R[0,0]*a+R[1,0]*b+R[2,0]; dy=R[0,1]*a+R[1,1]*b+R[2,1]; dz=R[0,2]*a+R[1,2]*b+R[2,2]; k=-1; best=1e9; g=1.
            if C[1]<0:
                if dz>1e-6:
                    s=(ZT-C[2])/dz; y=C[1]+s*dy
                    if y<0 and C[0]+s*dx<TR and s<best: best=s; k=0
                if dz<-1e-6:
                    s=(ZB-C[2])/dz; y=C[1]+s*dy
                    if y<0 and C[0]+s*dx<TR and s<best: best=s; k=1
                if dx>1e-6:
                    s=(TR-C[0])/dx; y=C[1]+s*dy; z=C[2]+s*dz
                    if y<0 and ZB<z<ZT and s<best: best=s; k=2
            if k>=0:
                x=C[0]+best*dx; y=C[1]+best*dy; z=C[2]+best*dz
                if k==0: tex(ceil,(x+9.)*PR-.5,-y*PR-.5,col)
                elif k==1: tex(floor,(x+9.)*PR-.5,-y*PR-.5,col)
                else: tex(side,-y*PR-.5,(ZT-z)*PR-.5,col)
                g=gI*(1.+lit*np.exp(y/1.3)); rm[v,u]+=1.
                for c in range(3): out[v,u,c]+=255.*(1.-np.exp(-col[c]*g/255.*1.)) if False else min(col[c]*g,255.+.0*g)
                continue
            # outside: the country, then the wall in front of it
            ex=dx*DV+C[0]-CV[0]; ey=dy*DV+C[1]-CV[1]; ez=dz*DV+C[2]-CV[2]; qx=VR[0,0]*ex+VR[0,1]*ey+VR[0,2]*ez; qy=VR[1,0]*ex+VR[1,1]*ey+VR[1,2]*ez; qz=VR[2,0]*ex+VR[2,1]*ey+VR[2,2]*ez
            if qz<1e-3: qz=1e-3
            x=W/2+984.*qx/qz+200.-.5; y=H/2+984.*ry*qy/qz+250.-.5; n=val.shape[1]-1.
            if x<0: x=-x
            if x>n: x=2*n-x
            n=val.shape[0]-1.
            if y>n: y=2*n-y
            tex(val,x,y,col); o0=col[0]*gV; o1=col[1]*gV; o2=col[2]*gV
            dn=dy*ct-dz*st
            if abs(dn)>1e-9:
                s=((0.-C[1])*ct-(ZB-C[2])*st)/dn
                if s>0:
                    x=C[0]+s*dx; y=C[1]+s*dy; z=C[2]+s*dz; hh=y*st+(z-ZB)*ct
                    if 0<=hh<=HT and x<TR and x>-10.99:
                        tx=(x+11.)*PW-.5; ty=(HT-hh)*PW-.5; i=min(max(int(ty+.5),0),op.shape[0]-1); j=min(max(int(tx+.5),0),op.shape[1]-1); al=1.-op[i,j]/255.*opn; tex(wall,tx,ty,col); g=gW*(1.-.25*np.exp(-hh/.35)*st)
                        o0=o0*(1-al)+col[0]*g*al; o1=o1*(1-al)+col[1]*g*al; o2=o2*(1-al)+col[2]*g*al
            out[v,u,0]+=min(o0,330.); out[v,u,1]+=min(o1,330.); out[v,u,2]+=min(o2,330.)
def fall():
    """angle of the wall for every film frame (degrees), a jolt first, then it goes over like a felled tree"""
    t=np.zeros(200); 
    for i in range(200):
        q=i-HIT
        if q<0: continue
        t[i]=1.1*(1-np.exp(-q/1.6)*np.cos(q*1.5)) if q<9 else t[i-1]
    return t
def angle(x):
    """x film frame (may be a fraction)"""
    q=x-HIT; n=SLAM-HIT
    if q<=0: return 0.
    jolt=1.3*(1-np.exp(-q/1.7)*np.cos(q*1.6))
    if x<=SLAM: p=np.clip((q-6)/(n-6),0,1); return float(jolt+(91.5-jolt)*(.10*p**1.6+.90*p**3.3))
    e=x-SLAM; return float(91.5-2.1*np.exp(-e/5.)*abs(np.sin(e*np.pi/7.)))
def cam(x):
    """virtual camera: takes over the turn of the recorded one, calms down, faces the country, goes out over the fallen wall and whips to the right into the next shot"""
    t=max(0.,x-A0); tau=5.; d=tau*(1-np.exp(-t/tau)); yaw=G.p[0]+1.15*d; C=np.array([-.0632*d,-G.D+.0537*d,.0085*d]); pit=G.p[1]-.02*d; rol=G.p[2]
    yaw+=-12.*ss(846,892,x)-4.*ss(892,916,x)-.055*max(0.,x-911)**2.1; pit+=2.2*ss(842,862,x)-4.6*ss(856,884,x)+2.0*ss(886,906,x)-.07*max(0.,x-911)**2.02
    go=max(0.,x-866)/59.; C=C+np.array([.55,8.6,1.])*np.array([ss(872,925,x),go**1.45 if go<1 else 1+1.45*(go-1),.35*ss(878,904,x)+1.9*ss(903,924,x)])
    def shake(t0,a,f): q=x-t0; return a*np.exp(-q/f)*np.array([np.sin(q*2.3),np.cos(q*2.9+.4),np.sin(q*1.7+1.)]) if q>=0 else np.zeros(3)
    s=shake(HIT,.22,5.)+shake(SLAM,.85,6.5); return C,rotm(yaw+s[0],pit+s[1],rol+s[2]*.5),G.cam[2]
def noise1(n,seed,sc):
    r=np.random.default_rng(seed); o=np.zeros(n)
    for a,w in ((sc,1.),(sc/3,.5),(sc/8,.28)): m=int(n/a)+4; o+=w*np.interp(np.arange(n)/a,np.arange(m),r.random(m))
    return o/1.78
def fbm(h,w,seed,sc):
    r=np.random.default_rng(seed); o=np.zeros((h,w),np.float32)
    for a,g in ((sc,1.),(sc/2,.5),(sc/4,.26),(sc/8,.14)): o+=g*cv2.resize(r.random((int(h/a)+3,int(w/a)+3)).astype(np.float32),(w,h),interpolation=cv2.INTER_CUBIC)
    return o/1.9
class Scene:
    def __init__(s):
        q=np.load('projects/edit04/cl/wall4.npz'); s.wall=q['im'].copy(); s.op=q['op'].copy(); hh,ww=s.op.shape; top=(3+15*noise1(ww,3,90)**1.6).astype(int); rg=(3+15*noise1(hh,4,80)**1.6).astype(int); rim=(5+13*noise1(ww,5,40)).astype(int); rr=(5+13*noise1(hh,6,40)).astype(int); gr=fbm(hh,ww,7,14)
        ty,tx=np.mgrid[0:hh,0:ww]; cut=(ty<top[None,:])|(tx>=ww-rg[:,None]); ed=((ty<(top+rim)[None,:])|(tx>=ww-(rg+rr)[:,None]))&~cut; c=np.array([150,166,172])*(.62+.62*gr[...,None]); w_=cv2.GaussianBlur(ed.astype(np.float32),(0,0),1.)[...,None]; s.torn=np.clip(s.wall*(1-w_)+c*w_,0,255).astype(np.uint8); s.op[cut]=255; s.N=[fbm(540,1400,i,120) for i in (11,12,13)]; s.hud=None; r=np.load('projects/edit04/cl/room3.npz'); s.ceil,s.side,s.floor=r['ceil'],r['side'],r['floor']; s.val=np.load('projects/edit04/cl/val3.npz' if os.path.exists('projects/edit04/cl/val3.npz') else 'projects/edit04/cl/val2.npz')['im']
        C,R,f=Place('r4').cam(1716); d=np.asarray(R)[2]; az=np.arctan2(d[0],d[1]); psi=np.radians(-(15.)); a=az-psi; Z=np.array([[np.cos(a),np.sin(a),0],[-np.sin(a),np.cos(a),0],[0,0,1.]]); s.VR=np.asarray(R)@Z; s.CV=np.array([0.,-4.,0.])
    def view(s,x,n=4,w=W,h=H,shut=.5,spread=True):
        out=np.zeros((h,w,3)); rm=np.zeros((h,w))
        for i in range(n):
            t=x+((i+.5)/n-.5)*shut; th=angle(t); C,R,f=cam(t); q=th/90.; opn=float(ss(HIT-5,HIT+6,t)); ad=1+.24*float(ss(HIT-4,HIT+6,t))*(1-float(ss(852,890,t)))
            gI=1+.42*float(ss(.05,.8,q)); lit=.55*float(ss(.02,.6,q)); gW=1+.75*float(ss(.25,1.,np.sin(np.radians(min(th,90.)))))-.0
            jx,jy=((i*.618034+.25)%1.,(i*.754878+.5)%1.) if n>1 else (.5,.5)
            shoot(C,np.ascontiguousarray(R),f*w/W,RY,np.radians(th),opn,s.torn if t>=HIT-1 else s.wall,s.op,s.val,s.ceil,s.side,s.floor,np.ascontiguousarray(s.VR),s.CV,70.,G.ZT,G.ZB,G.TR,gI,gW,ad,lit,jx,jy,out,rm,w,h)
        return (out/n).astype(np.float32),(rm/n).astype(np.float32)
    def dust(s,o,x):
        """soft puffs of plaster dust where the wall tears off and where it lands"""
        C,R,f=cam(x); h,w=540,960; v,u=np.mgrid[0:h,0:w]; a=(u+.5-w/2)/(f/2); b=(v+.5-h/2)/(f/2*RY); d=np.stack([R[0,j]*a+R[1,j]*b+R[2,j] for j in range(3)],-1); d/=np.linalg.norm(d,axis=-1,keepdims=True)
        def seg(A,B,sig,up):
            A=np.array(A,float); B=np.array(B,float); e=B-A; L=np.linalg.norm(e); e/=L; r=A-C; de=d@e; dr=d@r; er=e@r; den=np.maximum(1-de*de,1e-5); t=np.clip((de*dr-er)/den,0,L); P=r+t[...,None]*e; z=np.maximum((P*d).sum(-1),.05); q=P-z[...,None]*d; q[...,2]*=up; return np.exp(-(q**2).sum(-1)/(2*sig*sig)),z
        az=np.degrees(np.arctan2(d[...,0],d[...,1]))+40; el=np.degrees(np.arcsin(np.clip(d[...,2],-1,1)))+30; out=np.zeros((h,w),np.float32)
        def tx_(i,sx,sy,ph): return cv2.remap(s.N[i],((az*sx+ph*3)%1390).astype(np.float32),np.clip(el*sy+ph*5+60,0,538).astype(np.float32),cv2.INTER_LINEAR)
        q=x-HIT
        if 0<=q<46:
            for (A,B),g in (((( -9,.02,G.ZT),(G.TR,.02,G.ZT)),1.),(((G.TR,.02,G.ZT),(G.TR,.02,G.ZB)),.8)): m,z=seg(A,B,.05+.34*(1-np.exp(-q/16.)),.8); out=1-(1-out)*(1-.42*g*np.exp(-q/15.)*min(1,(q+1)/3)*m*np.clip(tx_(0,16,16,q*.7)*1.7-.35,0,1))
        q=x-SLAM
        if 0<=q<44:
            sg=.2+1.15*(1-np.exp(-q/9.)); am=.95*np.exp(-q/16.)*min(1,(q+1.)/2)
            for A,B in (((-9,HT,G.ZB+.1),(G.TR,HT,G.ZB+.1)),((G.TR,.1,G.ZB+.1),(G.TR,HT,G.ZB+.1))): m,z=seg(A,B,sg,1.25); out=1-(1-out)*(1-am*m*np.clip(tx_(1,11,13,q*1.1)*2.1-.42,0,1))
        m=cv2.resize(out.astype(np.float32),(W,H),interpolation=cv2.INTER_LINEAR)[...,None]; return o*(1-m)+np.array([188,203,210],np.float32)*m
    def full(s,i,n=5):
        """finished film frame i"""
        if s.hud is None:
            z=np.load('projects/edit04/cl/hud3.npz'); s.hud={k:z[k].astype(np.float32) for k in z.files}; z=None
        o,_=s.view(i,n); o=s.dust(np.minimum(o,290.),float(i)); o=np.where(o>225,225+30*(1-np.exp(-(o-225)/30.)),o); H_=s.hud; k=i+OFS; fade=1.
        def put(o,a,p,g=1.): return o*(1-g*a[...,None])+g*p
        o=put(o,H_['A'],H_['P'],fade); y0=(cam(float(i))[1]); az=np.degrees(np.arctan2(y0[2,0],y0[2,1])); z0=rotm(*G.p[:3]); a0=np.degrees(np.arctan2(z0[2,0],z0[2,1])); dx=-(az-a0)*4.08; M=np.float32([[1,0,dx],[0,1,0]]); q=slice(40,84); wn=(ss(626,660,np.arange(W))*(1-ss(1262,1298,np.arange(W)))).astype(np.float32)[None]; a=cv2.warpAffine(H_['An'],M,(W,H))*wn; p=cv2.warpAffine(H_['Pn'],M,(W,H))*wn[...,None]; o=put(o,a,p,fade)
        for nm,t0,t1 in (('w',851,857),('c',0,0),('k',940,950)):
            g=(1. if i<884 else CF.get(str(i),0.)) if nm=='c' else 1-float(ss(t0,t1,i)); 
            a_,p_=H_['A'+nm],H_['P'+nm]
            if nm=='c' and CD.get(str(i),0): a_=np.roll(a_,CD[str(i)],0); p_=np.roll(p_,CD[str(i)],0)
            if g>0: o=put(o,a_,p_,g)
        f=next(rd(k,k+1,1,W,H))[1].astype(np.float32); m=cv2.imread(f'projects/edit04/cl/him4/{k:05d}.png',0).astype(np.float32)[...,None]/255.; g=1+.16*float(ss(850,892,i)); return o*(1-m)+np.minimum(f*g,255)*m
if __name__=='__main__':
    S=Scene(); a=sys.argv
    if a[1]=='look':
        O=[]
        for i in a[5:]: o,_=S.view(float(i),4,int(a[4]),int(a[4])*9//16); o=np.clip(o,0,255).astype(np.uint8); cv2.putText(o,i,(8,30),0,.9,(0,255,255),2); O.append(o)
        c=int(a[3])
        while len(O)%c: O.append(O[0]*0)
        cv2.imwrite(a[2],np.vstack([np.hstack(O[i:i+c]) for i in range(0,len(O),c)]),[1,88])
    if a[1]=='still':
        os.makedirs(a[2],exist_ok=True)
        for i in a[3:]: cv2.imwrite(f'{a[2]}/{int(i):05d}.png',np.clip(S.full(int(i)),0,255).astype(np.uint8))
    if a[1]=='part':
        n,p,A,B=map(int,a[2:6])
        for i in range(A+p,B,n):
            o=f'projects/edit04/pc/f/{i:05d}.png'
            if os.path.exists(o) and 'redo' not in a: continue
            if i<END: f=S.full(i)
            else: f=next(rd(i+563,i+564,1,W,H))[1]
            cv2.imwrite(o,np.clip(f,0,255).astype(np.uint8)); print(i,flush=True)
