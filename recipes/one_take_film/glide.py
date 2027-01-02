"""From my shoulder to his: film pictures of the flight.  glide.py out_dir scale i i i | a:b:step     (i 0 = my 460 .. N = his 1193)"""
import sys,os,cv2,numpy as np,time,pickle; sys.path[:0]=['projects/bad05','.']
from scipy.spatial.transform import Rotation as Ro,Slerp
from field import Field,RY,lens
from bcar import *
from seg import film
from pm import smooth
N=29; A0,B1=460,1193; LB=(957*KX,CB[0]*KX,(CB[1]-Y0)*KY); LA=(1004.,960.,540.)
W=Duel('p2'); Q=np.load('projects/bad05/trk/p2/a460.npz'); IA=Q['I']; BG=Q['bg']; car=Q['car'].astype(np.float32)/255; HA_=Q['hud']; RA=film('a',A0).copy()
r=1-.76*np.sin(np.pi*(np.arange(N)+.5)/N)**2; TAU=np.concatenate([[0],np.cumsum(r)]); TAU=A0+(B1-715-A0)*TAU/TAU[-1]
sm=lambda x: (lambda u:u*u*u*(u*(6*u-15)+10))(np.clip(x,0,1))
def tau_(i): return np.interp(i,np.arange(N+1),TAU)
def camera(i):
    u=np.clip(i/N,0,1); e=sm(u); tau=tau_(i); Ca,Ra,_=W.cam('a',A0); Ca=Ca+(P(W,tau)-P(W,A0)); tb=max(tau+715,1181.); Cb,Rb,_=W.cam('b',tb)
    yaw=np.radians(-.25*min(i,8)*(1-min(i,8)/16)); Ra=Ra@Ro.from_rotvec([0,0,yaw]).as_matrix()
    C=(1-e)*Ca+e*Cb; R=Slerp([0,1],Ro.from_matrix(np.stack([Ra,Rb])))(e).as_matrix(); el=sm(.5*u+.5*e); f=np.exp((1-el)*np.log(LA[0])+el*np.log(LB[0])); return C,R,(f,(1-el)*LA[1]+el*LB[1],(1-el)*LA[2]+el*LB[2]),tau,e
inv=np.load(Z+f'a_{A0:05d}.npy').astype(np.float32); hA,wA=inv.shape; u_,v_=np.meshgrid((np.arange(wA)+.5)*2-.5,(np.arange(hA)+.5)*2-.5); zA=1/np.maximum(inv,1e-3); Ca0,Ra0,_=W.cam('a',A0); PA=(np.stack([(u_-960)/1004*zA,(v_-442)/1004*zA,zA],-1)@Ra0+Ca0).astype(np.float32); UA=u_.astype(np.float32); VA=((v_+.5)*1080/884-.5).astype(np.float32); cA=cv2.resize(car,(wA,hA),interpolation=cv2.INTER_AREA)
m=cA>.5; zc=np.where(m,zA,0); g=cv2.GaussianBlur((m&(zA>1.5)&(zA<5)).astype(np.float32),(0,0),9); zs=cv2.GaussianBlur((zc*(zA>1.5)*(zA<5)).astype(np.float32),(0,0),9)/np.maximum(g,1e-3); zq=np.where(m,np.clip(zs,2.2,4.2),zA); PC=(np.stack([(u_-960)/1004*zq,(v_-442)/1004*zq,zq],-1)@Ra0+Ca0).astype(np.float32); HB_=hudb(4)
GF=np.load('projects/bad05/trk/p2/gfull.npz'); GT=GF['T']; gx0,gx1,gy0,gy1,gct=GF['box']; _z=np.load('projects/bad05/trk/p2/ground.npz'); _X0,_,_Y0,_,_CH,_CT=_z['box']; _G=np.load('projects/bad05/trk/p2/groundtex.npz')['G'][::8,::8]; _G=cv2.GaussianBlur(_G.astype(np.float32),(0,0),11)
_gx,_gy=np.meshgrid(np.arange(gx0+.05,gx1-.05,.1),np.arange(gy0+.05,gy1-.05,.1)); _gz=cv2.remap(_G,((_gx-_X0)/.1-.0625).astype(np.float32),((_gy-_Y0)/.1-.0625).astype(np.float32),cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE); PG=np.stack([_gx,_gy,_gz],-1).astype(np.float32)[::-1]; UG=((_gx-gx0)/gct-.5).astype(np.float32)[::-1]; VG=((_gy-gy0)/gct-.5).astype(np.float32)[::-1]
def floor(C,R,L,w,h): return draw(PG,UG,VG,np.ones(PG.shape[:2],bool),C,R,L,GT,w,h,9.,GT.shape[1],GT.shape[0])[:2]
F=None; CF='projects/bad05/trk/p2/field.pkl'
def field():
    global F
    if F is None:
        if os.path.exists(CF): F=pickle.load(open(CF,'rb')); F.W=W
        else:
            src=[('a',k) for k in (449,452,455,457,459,460)]+[('b',k) for k in (1182,1184,1186,1188,1190,1193,1196,1199,1206,1214)]; src=[q for q in src if os.path.exists(Z+f'{q[0]}_{q[1]:05d}.npy')]; F=Field('p2',src,W); C,R,L,_,_=camera(0); F.sky(C,R,L,192,108); q=F.W; F.W=None; pickle.dump(F,open(CF,'wb'),4); F.W=q
    return F
def rays(R,L,w,h):
    k=w/1920; fx,px,py=L; x=(np.arange(w)+.5-px*k)/(fx*k); y=(np.arange(h)+.5-py*k)/(fx*k*RY); x,y=np.meshgrid(x,y); return np.stack([x,y,np.ones_like(x)],-1).astype(np.float32)
def over(o,im,a): return o*(1-a[...,None])+im*a[...,None]
_t={}
def pic_(k):
    if k not in _t: _t.clear(); _t[k]=film('b',k)
    return _t[k]
def frame(i,sc=1.,blur=True,parts=False):
    w,h=int(1920*sc),int(1080*sc); C,R,L,tau,e=camera(i); tb=tau+715; fld=field(); ry=rays(R,L,w,h)
    im,cov,zb=fld.view(C,R,L,w,h,prefer=lambda q:1. if q['c']=='a' else .6); sk=fld.sky(C,R,L,w,h); fl_,zf=floor(C,R,L,w,h); down=(ry@R.astype(np.float32))[...,2]<-.015*np.linalg.norm(ry,axis=-1)
    a=np.clip((cov-.01)/.16,0,1); a=np.where(zf>0,a,np.clip(cov/.02,0,1)); base=np.where((zf>0)[...,None],fl_,sk); o=over(base,im,a); hole=(down&(zf==0)&(a<.5)).astype(np.uint8)
    if hole.any(): q=smooth(cv2.resize(o,(w//4,h//4),interpolation=cv2.INTER_AREA).astype(np.float32),cv2.dilate(cv2.resize(hole,(w//4,h//4),interpolation=cv2.INTER_NEAREST),np.ones((5,5),np.uint8))); o=over(o,cv2.resize(q,(w,h),interpolation=cv2.INTER_CUBIC),cv2.GaussianBlur(cv2.dilate(hole,np.ones((3,3),np.uint8)).astype(np.float32),(0,0),2))
    Zt=np.where(a>.5,zb,np.where(zf>0,zf,0)); Zt=np.where(Zt>0,Zt,200.).astype(np.float32); who=np.zeros((h,w),np.float32)
    # my frame 460 itself, buttons out
    ok=np.ones((hA,wA),bool); ok[:2]=ok[-2:]=False; ok[:,:2]=ok[:,-2:]=False; ok&=cA<.25; a1,z1,ub,vb=draw(PA,UA,VA,ok,C,R,L,BG,w,h,1.35); wa=(1-sm((i-5)/8))*(z1>0)*(z1>Zt*.85); ed=cv2.GaussianBlur((z1>0).astype(np.float32),(0,0),3*sc+1); wa=(wa*np.clip((ed-.5)*2,0,1)).astype(np.float32); o=over(o,a1,wa); Zt=np.where(wa>.5,z1,Zt)
    # my car: first as my camera saw it, then as his did; never see-through
    wh=float(sm((tb-1182.5)/4)); rho=sm(i/12); d=P(W,tau)-P(W,A0)+rho*(off(tb)-fix(W)); col=np.zeros((h,w,3),np.float32); sw=np.zeros((h,w),np.float32); al=np.zeros((h,w),np.float32)
    if wh<1: ac,zc_,ub,vb=draw(PC+d.astype(np.float32),UA,VA,(cA>.3),C,R,L,IA,w,h,1.6); ma=cv2.remap(car,ub,vb,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)*(zc_>0); col+=ac*(ma*(1-wh))[...,None]; sw+=ma*(1-wh); al=np.maximum(al,ma); Zc=zc_
    if wh>0:
        kb=int(np.clip(round(tb),1182,1199)); K=[kb]+[k for k in (1190,1186,1194,1197) if k!=kb]; ic,mi=mycar(W,C,R,L,K,tau,w,h); col+=ic*(mi*wh)[...,None]; sw+=mi*wh; al=np.maximum(al*(wh<1),mi)
    o=over(o,col/np.maximum(sw,1e-4)[...,None],al); who=np.where(al>.5,1.,who)
    # his picture of this moment
    wb=float(sm((tb-1183.5)/5.))
    if tb>=1181.5:
        kb=int(np.clip(round(tb),1182,1199)); Pt,U,V,z=points(W,kb); my,his=masks(kb); ok=np.ones(z.shape,bool); ok[:2]=ok[-2:]=False; ok[:,:2]=ok[:,-2:]=False; tex=pic_(kb); g0=(1-HB_).astype(np.float32); C0,R0,_=W.cam('b',kb); C1,R1,_=W.cam('b',tb)
        if wb>0:
            b,zz,ub,vb=draw(Pt,U,V,ok,C,R,L,tex,w,h,1.4); g=cv2.remap(g0,ub,vb,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)*(zz>0); ins=cv2.GaussianBlur((zz>0).astype(np.float32),(0,0),2+10*(1-e)*sc); g=g*np.clip((ins-.5)*2,0,1); o=over(o,b,g*wb); Zt=np.where(g*wb>.5,zz,Zt)
        # his own car stands in front, solid from the first moment
        hq=(his>.5)&(z<np.median(z[his>.8])*2); g2=cv2.GaussianBlur(hq.astype(np.float32),(0,0),7); z2=cv2.GaussianBlur(np.where(hq,z,0).astype(np.float32),(0,0),7)/np.maximum(g2,1e-3); z2=np.where(g2>1e-3,z2,z); Pq=(Pt-C0.astype(np.float32))*(z2/np.maximum(z,1e-3))[...,None].astype(np.float32)
        D=(Pq@R0.T.astype(np.float32)@R1.astype(np.float32)+C1.astype(np.float32)).astype(np.float32); b,zz,ub,vb=draw(D,U,V,ok&(g2>.02),C,R,L,tex,w,h,2.5); hm=cv2.resize(his,(1920,1080),interpolation=cv2.INTER_LINEAR) if False else hismask(kb); g=cv2.remap(hm*g0,ub,vb,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)*(zz>0); o=over(o,b,g); who=np.where(g>.5,2.,who)
    if blur and 0<i<N:
        # smear along the real movement of every point over half a frame
        X=ry*Zt[...,None]@R.astype(np.float32)+C.astype(np.float32); V2=[]
        sh=.16*np.sin(np.pi*i/N)**2
        for di in (-sh,sh):
            C2,R2,L2,t2,_=camera(i+di); dc=(P(W,t2)-P(W,tau)).astype(np.float32); cb,_,_=W.cam('b',max(t2+715,1181.)); cb0,_,_=W.cam('b',max(tb,1181.)); Y=X+np.where((who==1)[...,None],dc,0)+np.where((who==2)[...,None],(cb-cb0).astype(np.float32),0); p=(Y-C2.astype(np.float32))@R2.T.astype(np.float32); zz=np.maximum(p[...,2],.05); k=w/1920; V2.append(np.stack([L2[1]*k+L2[0]*k*p[...,0]/zz-.5,L2[2]*k+L2[0]*k*RY*p[...,1]/zz-.5],-1))
        gx,gy=np.meshgrid(np.arange(w,dtype=np.float32),np.arange(h,dtype=np.float32)); v=(V2[1]-V2[0]).astype(np.float32); n=np.linalg.norm(v,axis=-1,keepdims=True); v=v*np.minimum(1,38*sc/np.maximum(n,1e-3)); v=cv2.GaussianBlur(v,(0,0),2); acc=np.zeros_like(o); M=11
        for q in map(float,np.linspace(-.5,.5,M)): acc+=cv2.remap(o.astype(np.float32),gx+v[...,0]*q,gy+v[...,1]*q,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
        o=acc/M
    if i<9: t=1-sm(i/8.); H=cv2.GaussianBlur(HA_.astype(np.float32),(0,0),1.5)*t; H=cv2.resize(H,(w,h)); o=over(o,cv2.resize(RA,(w,h),interpolation=cv2.INTER_AREA).astype(np.float32),H)
    if i>=N-6: t=float(sm((i-(N-6))/6.)); b=film('b',int(round(tb))); b=cv2.resize(b,(w,h),interpolation=cv2.INTER_AREA) if sc<1 else b; hb=cv2.resize(cv2.GaussianBlur(HB_.astype(np.float32),(0,0),2),(w,h)); t2=float(sm((i-(N-3))/3.)); o=over(o,b.astype(np.float32),np.maximum(hb*t,t2))
    return np.clip(o,0,255).astype(np.uint8)
if __name__=='__main__':
    out,sc=sys.argv[1],float(sys.argv[2]); os.makedirs(out,exist_ok=True); L=[]
    for a in sys.argv[3:]: L+=list(range(*map(int,a.split(':')))) if ':' in a else [int(a)]
    for i in L: t=time.time(); cv2.imwrite(f'{out}/{i:03d}.png',frame(i,sc),[cv2.IMWRITE_PNG_COMPRESSION,1]); C,R,Ln,tau,e=camera(i); print(i,'mine %.1f his %.1f e %.2f'%(tau,tau+715,e),'%.1fs'%(time.time()-t),flush=True)
