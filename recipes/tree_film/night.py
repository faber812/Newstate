"""The world of a kill as a New Year's evening. World() = one picture with metres and normals, night() = that picture lit by the bulbs, with snow on the ground and in the air."""
import numpy as np,cv2,numba as nb,sys
sys.path[:0]=['projects/ny27','.']; from fx import Kmat,proj,smooth,lin,bulblight,up2,Lights,FX,FY,UP,W,H
WARM=np.array([1.,.62,.28],np.float32); LUM=np.array([.25,.65,.10],np.float32); w_,h_=960,540
u_,v_=np.meshgrid(np.arange(w_)*2+.5,np.arange(h_)*2+.5)
def gf(I,p,r,e):
    """guided filter: p takes the edges of the grey picture I"""
    b=lambda a:cv2.boxFilter(a,-1,(2*r+1,2*r+1),borderType=cv2.BORDER_REFLECT); mi,mp=b(I),b(p); a=(b(I*p)-mi*mp)/(b(I*I)-mi*mi+e); return b(a)*I+b(mp-a*mi)
def fit(e,q,n=14,k=.06):
    wt=np.ones_like(e)
    for _ in range(n):
        A=np.array([[np.sum(wt*e*e),np.sum(wt*e)],[np.sum(wt*e),np.sum(wt)+len(e)*.02]]); b=np.array([np.sum(wt*e*q),np.sum(wt*q)]); a_,b_=np.linalg.solve(A,b); rs=(a_*e+b_-q)/q; wt=1/(1+(rs/k)**2)
    return a_,b_
class World:
    """f: picture 1080p sRGB, disp: inverse depth 960x540, pose of the wall, wall and floor boxes in metres (or None)"""
    def __init__(s,f,disp,R,t,z=1.,wall=None,floor=None,far=.004,flat=1.,own=None,past=False,holes=None,deck=None,thru=False):
        s.f=lin(f); s.R,s.t,s.z=R,t,z; K=Kmat(z); r=np.stack([(u_-960)/K[0,0],(v_-540)/K[1,1],np.ones_like(u_)],-1).astype(np.float32); s.ray=r; Rf=R.astype(np.float32); c=(-R.T@t).astype(np.float32); s.cam=c; rw=r@Rf; s.rw=rw
        g=cv2.resize(cv2.cvtColor(f.clip(0,255).astype(np.uint8),cv2.COLOR_RGB2GRAY),(w_,h_),interpolation=cv2.INTER_AREA).astype(np.float32)/255; d=disp.astype(np.float32); m0=float(d.max()); d=np.maximum(gf(g,d/m0,3,2e-4)*m0,0) if m0>0 else d; s.g=g
        s.own=own; X={}; q=[];e=[]; far_=np.full((h_,w_),1e6,np.float32)
        for nm,ax,bb in (('wall',2,wall),('floor',1,floor)):
            if bb is None: continue
            zz=np.where(np.abs(rw[...,ax])>1e-5,-c[ax]/np.where(np.abs(rw[...,ax])>1e-5,rw[...,ax],1),-1); zz=np.where(zz>.15,zz,far_); Q=rw*zz[...,None]+c; o=1 if ax==2 else 2; m=(zz<80)&(Q[...,0]>bb[0])&(Q[...,0]<bb[2])&(Q[...,o]>bb[1])&(Q[...,o]<bb[3]); X[nm]=(zz.astype(np.float32),Q,m,bb,o)
        if 'wall' in X and 'floor' in X: X['wall'][2][...]&=X['wall'][0]<=X['floor'][0]*1.02; X['floor'][2][...]&=(X['floor'][0]<X['wall'][0])|(past&~X['wall'][2])       # past: the ground goes on where the wall ends
        if own is not None:
            for nm in X: X[nm][2][...]&=own<.3                    # the creator stands before wall and floor
        for nm in X: zz,Q,m,bb,o=X[nm]; q.append(1/zz[m]); e.append(d[m])
        q=np.concatenate(q); e=np.concatenate(e); a_,b_=fit(e,q); s.fit=(a_,b_); Z=1/np.maximum(a_*d+b_,far); s.on={}; Z0=Z.copy()
        solid=None
        if past or holes: zz,Q,m,bb,o=X['wall']; solid=((zz<80)&(Q[...,0]>bb[0])&(Q[...,0]<bb[2]+.07)&(Q[...,1]>.0)).astype(np.float32)*(1. if own is None else 1-own)      # the wall as it was measured, whatever the depth says
        s.thru=np.zeros((h_,w_),np.float32) if thru else None
        for h in holes or (): zz,Q,m,bb,o=X['wall']; hk=smooth(Q[...,0],h[0]-.02,h[0]+.05)*(1-smooth(Q[...,0],h[2]-.05,h[2]+.02))*smooth(Q[...,1],h[1]-.02,h[1]+.05)*(1-smooth(Q[...,1],h[3]-.05,h[3]+.02)); s.thru=np.maximum(s.thru,(hk*(zz<80)*(1. if own is None else 1-own)).astype(np.float32)) if thru else None; solid*=1-hk      # but one can look through its windows
        for nm in X:
            zz,Q,m,bb,o=X[nm]; p=.5 if nm=='wall' else .8; fl=flat*(3. if own is not None and nm=='floor' else 1.); rr=np.clip(np.median((Z0/np.maximum(zz,1e-3))[m]),.55,1.8) if m.sum()>400 else 1.; k=(1-smooth(np.abs(Z0/np.maximum(zz*rr,1e-3)-1),.06*fl,.15*fl))*(1. if own is None else 1-own)*smooth(Q[...,0],bb[0]-p,bb[0])*(1-smooth(Q[...,0],bb[2],bb[2]+p))*smooth(Q[...,o],bb[1]-p*.4,bb[1])*(1-smooth(Q[...,o],bb[3],bb[3]+p*.4)); k=k if solid is None else np.maximum(k,solid) if nm=='wall' else k*(1-solid) if deck is None else (1-solid)*((zz<80)&(Q[...,2]>0)&(Q[...,0]>deck[0])&(Q[...,0]<deck[1]+deck[2]*Q[...,2]))*(1. if own is None else 1-own); k=cv2.GaussianBlur(k.astype(np.float32),(0,0),1.); s.on[nm]=k; Z=Z*(1-k)+np.minimum(zz,300)*k
        s.sky=(1-smooth(disp,.010*m0,.03*m0)).astype(np.float32); Z=Z*(1-s.sky)+300*s.sky; s.Z=Z.astype(np.float32); s.P=rw*s.Z[...,None]+c; z_=np.zeros((h_,w_),np.float32); s.wall=s.on.get('wall',z_); s.floor=s.on.get('floor',z_)
        G=cv2.GaussianBlur(rw*(1/np.maximum(a_*cv2.GaussianBlur(d,(0,0),1.5)+b_,far)).astype(np.float32)[...,None]+c,(0,0),2.); gx=np.roll(G,-2,1)-np.roll(G,2,1); gy=np.roll(G,-2,0)-np.roll(G,2,0); N=np.cross(gx,gy); N/=np.linalg.norm(N,axis=-1,keepdims=True)+1e-9; vd=s.P-c; N*=np.where((N*vd).sum(-1,keepdims=True)>0,-1,1)
        for nm,n in (('floor',(0,1.,0)),('wall',(0,0,1.))):
            if nm in s.on: k=s.on[nm][...,None]; N=N*(1-k)+np.array(n,np.float32)*k
        s.N=(N/(np.linalg.norm(N,axis=-1,keepdims=True)+1e-6)).astype(np.float32); s.Zf=None
    def free(s,Q,soft=.10):
        """1 where the world point is in sight, 0 where something stands before it; picture place, distance"""
        if s.Zf is None: s.Zf=cv2.resize(s.Z if s.own is None else np.where(s.own>.45,np.minimum(s.Z,.9),s.Z).astype(np.float32),(W,H),interpolation=cv2.INTER_LINEAR)      # bulbs behind him are hidden
        p,z=proj(np.asarray(Q,np.float64),s.R,s.t,s.z); x=np.clip(np.nan_to_num(p[:,0]).round(),0,W-1).astype(int); y=np.clip(np.nan_to_num(p[:,1]).round(),0,H-1).astype(int); return np.where((p[:,0]>-60)&(p[:,0]<W+60)&(p[:,1]>-60)&(p[:,1]<H+60)&(z>.05),smooth(s.Zf[y,x]/np.maximum(z,1e-3),1-soft*1.6,1-soft*.6),0),p,z
@nb.njit(cache=True,fastmath=True)
def discs(O,x,y,rx,ry,col,soft):
    """soft round spots added to O; soft 0 = flat disc with a soft edge, 1 = a glow"""
    H,W=O.shape[:2]
    for i in range(len(x)):
        a=rx[i]*(1+1.8*soft[i])+1.5; b=ry[i]*(1+1.8*soft[i])+1.5
        for v in range(max(int(y[i]-b),0),min(int(y[i]+b)+2,H)):
            for u in range(max(int(x[i]-a),0),min(int(x[i]+a)+2,W)):
                d=np.sqrt(((u-x[i])/rx[i])**2+((v-y[i])/ry[i])**2)
                k=np.exp(-d*d*1.1) if soft[i]>.5 else min(max((1.-d)*rx[i]*.9+.5,0.),1.)
                if k<.004: continue
                for c in range(3): O[v,u,c]+=col[i,c]*k
def bulbs(s,L,lv,warm,core=9.,zoom=1.):
    """what the bulbs and their wires put on the picture: light to add and cover of the wires"""
    fr,p,z=s.free(L.P+np.array([0,0,.03])); C=np.zeros((H,W),np.float32); K=Kmat(s.z)
    for a,b in L.E:
        if min(z[a],z[b])<.12 or fr[a]+fr[b]<.1 or not(-80<p[a,0]<W+80 and -80<p[a,1]<H+80): continue
        cv2.line(C,tuple(int(v*8) for v in p[a]),tuple(int(v*8) for v in p[b]),float(.8*min(fr[a],fr[b])),max(int(round(.007*K[0,0]/z[a])),1),cv2.LINE_AA,3)
    i=np.where((fr>.02)&(z>.12))[0]; rx=np.maximum(L.r[i]*K[0,0]/z[i]*zoom,1.1); G=np.zeros((H,W,3),np.float32); q=(lv[i]*fr[i])[:,None]; col=(L.c[i]*core*q).astype(np.float32); one=np.ones(len(i),np.float32)
    dk=np.zeros((H,W,3),np.float32); discs(dk,p[i,0],p[i,1],rx*.9,rx*.9*FY/FX,(np.ones((len(i),3))*fr[i][:,None]).astype(np.float32),one*0); discs(G,p[i,0],p[i,1],rx,rx*FY/FX,col,one); discs(G,p[i,0],p[i,1],rx*.55,rx*.55*FY/FX,(np.ones((len(i),3))*core*.55*q).astype(np.float32),one); return G,C,np.clip(dk[...,0],0,1)
class Snow:
    """flakes in the air of a box of the world; they fall with the game's time"""
    def __init__(s,box,n,seed=1,v=1.1): r=np.random.default_rng(seed); s.b=np.array(box,float); s.q=r.random((n,3)); s.ph=r.random((n,2))*6.28; s.v=v*(.7+.6*r.random(n)); s.r=.0042*(.6+.9*r.random(n)**2)
    def at(s,t):
        a,b=s.b[:3],s.b[3:]; P=a+s.q*(b-a); P[:,1]=a[1]+np.mod(P[:,1]-a[1]-s.v*t,b[1]-a[1]); P[:,0]+=.16*np.sin(s.ph[:,0]+t*1.3)+.25*t; P[:,2]+=.16*np.sin(s.ph[:,1]+t*1.1); P[:,0]=a[0]+np.mod(P[:,0]-a[0],b[0]-a[0]); return P
def snowfall(s,sn,t,L,lv,amb,reach,focus=6.,dusk=(.62,.80,1.)):
    P=sn.at(t); fr,p,z=s.free(P,.03); k=reach(P)*fr; i=np.where((k>.03)&(z>.35))[0]
    if not len(i): return 0.
    P,p,z,k=P[i],p[i],z[i],k[i]; d2=((P[:,None]-L.P[None])**2).sum(-1); E=((L.I*lv)[None]*L.c.T[:,None]/(d2[None]+.02)).sum(-1).T; K=Kmat(s.z); coc=np.abs(1/z-1/focus)*5.5; r0=sn.r[i]*K[0,0]/z; rx=np.sqrt(r0**2+coc**2+.6); a=np.clip((r0**2+.25)/rx**2,0,1)*k; c=(np.array(dusk)*amb*.85+E*1.1)*a[:,None]*np.clip(z/.8,.2,1)[:,None]; G=np.zeros((H,W,3),np.float32); discs(G,p[:,0],p[:,1],rx.astype(np.float32),(rx*FY/FX).astype(np.float32),c.astype(np.float32),(rx<2.2).astype(np.float32)); return G
SKY=None
def heaven(s,gain=1.,turn=0.):
    """stars and northern lights in the direction of every pixel (half size)"""
    global SKY
    if SKY is None: SKY=np.load('projects/ny27/tmp/sky.npy').astype(np.float32)
    d=s.rw/np.linalg.norm(s.rw,axis=-1,keepdims=True); a=np.arctan2(d[...,0],d[...,2])-np.arctan2(s.sky0[0],s.sky0[1])+turn; a=(a+np.pi)%(2*np.pi)-np.pi; e=np.maximum(d[...,1],0)/np.maximum(np.hypot(d[...,0],d[...,2]),1e-3); h,w=SKY.shape[:2]; x=((np.tan(np.clip(a,-.9,.9))+1.3)/2.6*(w-1)).astype(np.float32); y=((e+.1)/1.3*(h-1)).astype(np.float32); return cv2.remap(SKY[...,:3],x,y,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)*gain
def night(s,L,lv,w,amb=.6,dusk=(.40,.60,1.),snow=1.,low=.28,inside=1.,wrap=.12,core=9.,sky=0.,skyc=(.10,.17,.36),ground=None,deep=-1.5,floor=1.,zmin=0.,skygain=5.,grain=1.,guard=None,fill=0):
    """s World, L Lights with colours L.c, lv level of every bulb, w 0..1 how far the evening has come at every pixel (half size)"""
    I=s.f; dusk=np.array(dusk,np.float32); E=np.zeros((h_,w_,3),np.float32)
    for c in np.unique(L.c.round(3),axis=0):
        m=(np.abs(L.c-c).max(1)<.01)&(lv>.001)
        if m.any(): E+=bulblight(s.P.astype(np.float32),s.N,L.P[m].astype(np.float32),(L.I*lv)[m].astype(np.float32),wrap,.0035)[...,None]*c.astype(np.float32)
    lum=cv2.resize(s.f,(w_,h_),interpolation=cv2.INTER_AREA)@LUM; Z=s.Z; far=smooth(Z,45,110)
    ins=s.thru*(1-s.wall*smooth(lum,.16,.30))*inside if s.thru is not None else smooth(-s.P[...,2],.12,.35)*(1-s.wall)*(1-far)*inside if s.inbox is None else smooth(-s.P[...,2],.12,.35)*(1-s.wall)*(1-far)*inside*((s.P[...,0]>s.inbox[0])&(s.P[...,0]<s.inbox[2])&(s.P[...,1]>s.inbox[1])&(s.P[...,1]<s.inbox[3])); ins=cv2.GaussianBlur(ins.astype(np.float32),(0,0),1.2)
    E=up2(E); wf=up2(w.astype(np.float32))[...,None]; insf=up2(ins)[...,None]; ny=up2(s.N[...,1]); lf=s.f@LUM; alb=I
    mist=0.
    if snow>0:
        ok=smooth(s.N[...,1],.60,.88)*np.maximum(s.floor*floor,(1-smooth(s.P[...,1],low,low+.25))*(s.P[...,1]>deep))*(1-s.wall)*(1-smooth(Z,60,160))*(1-ins)*smooth(Z,zmin,zmin*1.15+.01) if low<50 else smooth(s.N[...,1],.60,.88)*(1-s.wall)*(1-smooth(Z,60,160))*(1-ins)
        if ground is not None:                                  # only what has the colour of the ground: no man, no weapon
            g=cv2.resize(s.f,(w_,h_),interpolation=cv2.INTER_AREA); g=cv2.GaussianBlur(g,(0,0),1.); l=g@LUM; c=g/(l[...,None]+.004); q=0.
            for c0,l0,l1,sat in ground: q=np.maximum(q,smooth(l,l0*.6,l0)*(1-smooth(l,l1,l1*1.6))*(1-smooth(np.abs(c-np.float32(c0)).max(-1),sat,sat*1.7)))
            red=np.clip((g[...,0]/(g[...,1:].mean(-1)+.004)-1.7)/1.6,0,1)*smooth(g[...,0],.03,.09); ok=ok*np.maximum(q,red); ok=cv2.GaussianBlur(cv2.medianBlur((ok*255).astype(np.uint8),9).astype(np.float32)/255,(0,0),1.)
            if fill:                                            # small dark shadows in the grass at the creator's feet are ground too
                n,lab,st,_=cv2.connectedComponentsWithStats((ok<.5).astype(np.uint8)); k_=[i for i in range(1,n) if st[i,4]<fill and st[i,1]>428 and st[i,1]+st[i,3]<h_-1]; ok=np.maximum(ok,cv2.GaussianBlur(cv2.dilate(np.isin(lab,k_).astype(np.float32),np.ones((3,3))),(0,0),.8)) if k_ else ok
        if guard is not None: ok=ok*(1-guard)
        if s.own is not None: ok=ok*(1-s.own)
        base=cv2.GaussianBlur(lf,(0,0),14); tex=np.clip(lf/(base+.02),.35,1.8); a=up2(ok.astype(np.float32)); a=np.clip(a*1.15+(tex-1)*.30*grain*(a>.02),0,1)*snow; a=smooth(a,.18,.80); c=np.clip(.66+.20*grain*(tex-1)+.22*(base-.25),.3,.95)[...,None]*np.array([.93,.97,1.],np.float32); rd=np.clip((s.f[...,0]/(s.f[...,1:].mean(-1)+.004)-1.7)/1.8,0,1)*smooth(s.f[...,0],.02,.08); rd=cv2.GaussianBlur(rd.astype(np.float32),(0,0),1.)[...,None]; c=c*(1-rd)+c*np.array([.80,.045,.04],np.float32)*rd; a=(a[...,None]*wf).astype(np.float32); alb=alb*(1-a)+c*a; mist=a*rd                       # the red cloud of the hit keeps the game's own colours
    d=alb*dusk*amb*(.66+.34*np.clip(ny,0,1))[...,None]
    if guard is not None: q=up2(guard.astype(np.float32))[...,None]; d=d*(1-q)+alb*(dusk*.45+.50)*amb*1.35*(.66+.34*np.clip(ny,0,1))[...,None]*q      # the man who was hit stays easy to see
    if sky>0:
        fr=s.sky*smooth(lum,.12,.26)*smooth(s.rw[...,1],.012,.075); q=heaven(s,skygain); fr=up2(fr.astype(np.float32))[...,None]*sky; d=d*(1-fr)+(up2(q)+np.array(skyc,np.float32)*(.5+.5*I/.6))*fr
    I2=I*(1-wf)+d*wf; I2=I2*(1-insf*wf)+I*1.08*insf*wf; I2=I2*(1-mist)+I*.80*mist; o=I2+alb*E*(1-insf*.7); G,C,k=bulbs(s,L,lv,None,core); on=np.clip(wf,0,1); o=o*(1-(C*.85)[...,None]*on)*(1-k[...,None]*.55*on)+G; return o,E
def bloom(I,k=(.15,.09,.05),r=(4,18,70)):
    b=np.zeros_like(I); s=cv2.resize(np.minimum(I,14),(w_,h_),interpolation=cv2.INTER_AREA)
    for a,q in zip(k,r):
        n=max(int(q/12),1); t=cv2.resize(s,(w_//n,h_//n),interpolation=cv2.INTER_AREA) if n>1 else s; b+=cv2.resize(cv2.GaussianBlur(t,(0,0),q/2/n),(W,H),interpolation=cv2.INTER_CUBIC)*a
    return I*(1-.5*sum(k))+np.maximum(b,0)
def tone(I,k=1.):
    I=np.maximum(I*k,0); m=I.max(-1,keepdims=True); I=I+np.maximum(m-1.1,0)*.10; return I*(1+I*.10)/(1+I*.62)
def out(I): return (np.clip(I,0,1)**(1/UP)*255)
