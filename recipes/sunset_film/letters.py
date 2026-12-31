"""Solid letters: outlines of a variable font -> extruded triangles with normals; snow lies on every edge that looks up.
Text space: x right, y up, z towards the reader, metres."""
import numpy as np,mapbox_earcut as ear
from fontTools.ttLib import TTFont; from fontTools.varLib.instancer import instantiateVariableFont; from fontTools.pens.basePen import BasePen
class Flat(BasePen):
    def __init__(s,gs,n=7): super().__init__(gs); s.C=[]; s.n=n
    def _moveTo(s,p): s.C.append([p])
    def _lineTo(s,p): s.C[-1].append(p)
    def _curveToOne(s,a,b,c):
        p=np.array(s._getCurrentPoint(),float); a,b,c=map(lambda v:np.array(v,float),(a,b,c))
        for i in range(1,s.n+1): t=i/s.n; s.C[-1].append(tuple(p*(1-t)**3+3*a*t*(1-t)**2+3*b*t*t*(1-t)+c*t**3))
    def _qCurveToOne(s,a,c):
        p=np.array(s._getCurrentPoint(),float); a,c=np.array(a,float),np.array(c,float)
        for i in range(1,s.n+1): t=i/s.n; s.C[-1].append(tuple(p*(1-t)**2+2*a*t*(1-t)+c*t*t))
class Face:
    def __init__(s,path,**ax): s.f=instantiateVariableFont(TTFont(path),ax) if ax else TTFont(path); s.gs=s.f.getGlyphSet(); s.cm=s.f.getBestCmap(); s.cap=s.f['OS/2'].sCapHeight; s.upm=s.f['head'].unitsPerEm
    def line(s,text,track=0.):
        """contours in cap heights, x from 0; returns [(contour,...) per letter], width"""
        x=0.; O=[]
        for ch in text:
            g=s.gs[s.cm[ord(ch)]]; p=Flat(s.gs); g.draw(p); L=[]
            for c in p.C:
                a=np.array(c,float); a=a[np.r_[True,np.abs(np.diff(a,axis=0)).max(1)>1e-6]]
                if len(a)>2 and np.abs(a[0]-a[-1]).max()<1e-6: a=a[:-1]
                if len(a)>2: L.append(a/s.cap+[x,0])
            O.append(L); x+=(g.width)/s.cap+track
        return O,x-track
area=lambda a:.5*float((a[:,0]*np.roll(a[:,1],-1)-np.roll(a[:,0],-1)*a[:,1]).sum())
def inside(p,a):
    x,y=p; x0,y0=a[:,0],a[:,1]; x1,y1=np.roll(x0,-1),np.roll(y0,-1); c=(y0>y)!=(y1>y); return bool((c&(x<(x1-x0)*(y-y0)/np.where(y1==y0,1e-9,y1-y0)+x0)).sum()%2)
def solid(L,h,x0,y0,t,col,side=None,snow=0.,seed=1):
    """letters L (from Face.line) of height h at x0,y0, thickness t (front at z=0) -> v,n,c triangles"""
    V,N,C=[],[],[]; rng=np.random.default_rng(seed); ph=rng.random(8)*6.28; side=np.array(col)*.8 if side is None else np.array(side); col=np.array(col)
    def tri(a,b,c,n,k): V.append((a,b,c)); N.append(n if np.ndim(n)==2 else (n,n,n)); C.append((k,k,k))
    lump=lambda x:.75+.16*np.sin(x*1.9+ph[0])+.12*np.sin(x*3.7+ph[1])+.09*np.sin(x*7.3+ph[2])
    for G in L:
        G=[g*h+[x0,y0] for g in G]
        if not G: continue
        sg=np.sign(area(max(G,key=lambda g:abs(area(g))))); out=[g for g in G if np.sign(area(g))==sg]; ho=[g for g in G if np.sign(area(g))!=sg]
        for o in out:
            H=[q for q in ho if inside(q[0],o)]; P=np.concatenate([o]+H); E=np.cumsum([len(o)]+[len(q) for q in H]).astype(np.uint32); T=ear.triangulate_float64(P,E).reshape(-1,3)
            for a,b,c in T:
                p,q,r=[(P[i,0],P[i,1],0.) for i in (a,b,c)]; tri(p,q,r,(0,0,1.),col); p,q,r=[(P[i,0],P[i,1],-t) for i in (a,b,c)]; tri(p,q,r,(0,0,-1.),col)
        for g in G:
            s=sg                                                     # outward normal: right of the walking direction for counter-clockwise outer rings
            dd=np.roll(g,-1,0)-g; nn_=np.stack([dd[:,1],-dd[:,0]],1)*s; sm=nn_/np.maximum(np.linalg.norm(nn_,axis=1)[:,None],1e-9); ln=np.linalg.norm(dd,axis=1); vm=sm+np.roll(sm,1,0); vm/=np.maximum(np.linalg.norm(vm,axis=1)[:,None],1e-9); sharp=(sm*np.roll(sm,1,0)).sum(1)<.6; fv=np.clip((vm[:,1]-.5)/.35,0,1)
            for ii,(p,q) in enumerate(zip(g,np.roll(g,-1,0))):
                d=q-p; l=np.hypot(*d)
                if l<1e-6: continue
                n=np.array([d[1],-d[0]])/l*s; nn=(n[0],n[1],0.); a,b,c,e=(p[0],p[1],0.),(q[0],q[1],0.),(q[0],q[1],-t),(p[0],p[1],-t); tri(a,b,c,nn,side); tri(a,c,e,nn,side)
                if snow and n[1]>.5:
                    k=max(int(l/.5),1); f=min((n[1]-.5)/.35,1.); jj=(ii+1)%len(g); fa=f*.72 if sharp[ii] else fv[ii]; fb=f*.72 if sharp[jj] else fv[jj]; fl=lambda u:f+(fa-f)*max(1-u*l/.45,0)+(fb-f)*max(1-(1-u)*l/.45,0) if (sharp[ii] or sharp[jj]) else fa+(fb-fa)*u; W_=np.array([1.,1.,1.])*.86; e_=.10*snow
                    pr=[(e_*1.6,-.25),(e_*2.2,.25),(e_*1.2,.72),(-t*.25,1.),(-t*.75,1.),(-t-e_*1.2,.72),(-t-e_*2.2,.25),(-t-e_*1.6,-.25)]
                    for i in range(k):
                        A,B=p+d*i/k,p+d*(i+1)/k; ha,hb=snow*fl(i/k)*lump(A[0]),snow*fl((i+1)/k)*lump(B[0])
                        for (z0,u0),(z1,u1) in zip(pr,pr[1:]):
                            a,b,c,e=(A[0],A[1]+ha*u0,z0),(B[0],B[1]+hb*u0,z0),(B[0],B[1]+hb*u1,z1),(A[0],A[1]+ha*u1,z1); m=np.cross(np.subtract(b,a),np.subtract(e,a)); m=m/(np.linalg.norm(m)+1e-9); m=m if m[1]>=-.2 else -m; m=tuple(m*.6+np.array([0,.4,0])); tri(a,b,c,m,W_); tri(a,c,e,m,W_)
    return np.array(V,np.float32),np.array(N,np.float32),np.array(C,np.float32)

def fine(v,n,c,thr):
    """cuts every triangle at its longest side until none is longer than thr"""
    while True:
        e=np.stack([np.linalg.norm(v[:,(i+1)%3]-v[:,i],axis=1) for i in range(3)],1); j=e.argmax(1); b=e.max(1)>thr
        if not b.any(): return v,n,c
        O=[]
        for a in (v,n,c):
            q=a[b]; r=np.arange(len(q)); k=j[b]; A,B,C=q[r,k],q[r,(k+1)%3],q[r,(k+2)%3]; m=(A+B)/2; O.append(np.concatenate([a[~b],np.stack([A,m,C],1),np.stack([m,B,C],1)]))
        v,n,c=[o.astype(np.float32) for o in O]
_g=np.random.default_rng(11).random((3,256,256)).astype(np.float32)
def noise(x,y,i=0):
    x,y=np.mod(x,256),np.mod(y,256); a,b=x.astype(int),y.astype(int); u,w=x-a,y-b; u,w=u*u*(3-2*u),w*w*(3-2*w); g=_g[i]; a1,b1=(a+1)%256,(b+1)%256; return (g[b,a]*(1-u)+g[b,a1]*u)*(1-w)+(g[b1,a]*(1-u)+g[b1,a1]*u)*w
def frost(v,n,c,top,amount=.30):
    """a breath of white frost on the painted metal, mostly under the upper edge; darker towards the ground"""
    x,y=v[...,0]+v[...,2]*.7,v[...,1]; q=.40*noise(x*1.1,y*1.1)+.35*noise(x*3.1,y*3.1,1)+.25*noise(x*8,y*8,2); yr=np.where(y>top[0]+.3,(y-top[0])/(top[1]-top[0]),y/top[0]); f=np.clip((q-.40)/.30,0,1)*amount*(.25+.75*np.clip((yr-.45)/.5,0,1)); red=(c.max(-1)-c.min(-1))>.1; f=np.where(red,f,0)[...,None]; w=np.float32([.80,.82,.86]); dim=(.70+.30*np.clip(y/4.,0,1))[...,None]; return ((c*(1-f)+w*f)*np.where(red[...,None],dim,1.)).astype(np.float32)
