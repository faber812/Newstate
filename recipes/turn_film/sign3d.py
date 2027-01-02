"""The letters that grow out of the hill: triangles lit by a sun, drawn by studio.raster into the place of endcam.
S=Sign(); S.draw(i,picture,Z,cam) -> picture with letters, their shadows, crumbs of earth and dust"""
import sys,json,cv2,numpy as np; sys.path[:0]=['projects/edit04','.']
from fontTools.ttLib import TTFont
from fontTools.pens.recordingPen import DecomposingRecordingPen
from scipy.spatial import Delaunay
from studio.raster import Scene
from signtime import up,RED,IN,F,BEAT
RY=json.load(open('projects/edit04/cl/cams_ry.json')); W,H=1920,1080
def lin(c): c=np.asarray(c,np.float32)/255; return np.where(c<=.04045,c/12.92,((c+.055)/1.055)**2.4)
def srgb(x): x=np.clip(x,0,1); return np.where(x<=.0031308,x*12.92,1.055*np.power(np.maximum(x,1e-8),1/2.4)-.055)*255
_f={}
def outline(font,c,step):
    t=_f.setdefault(font,TTFont(f'projects/edit04/cl/archivo_{font}.ttf')); gs=t.getGlyphSet(); pen=DecomposingRecordingPen(gs); gs[t.getBestCmap()[ord(c)]].draw(pen); ch=t['OS/2'].sCapHeight; P=[]; cur=[]
    for op,a in pen.value:
        if op=='moveTo': cur=[np.array(a[0],float)]
        elif op=='lineTo': cur.append(np.array(a[0],float))
        elif op=='qCurveTo':
            pts=[np.array(q,float) for q in a]; on=[]; 
            for k in range(len(pts)-1): on.append((pts[k],pts[k+1] if k==len(pts)-2 else (pts[k]+pts[k+1])/2))
            for q,e in on:
                s=cur[-1]
                for u in np.linspace(0,1,9)[1:]: cur.append((1-u)**2*s+2*u*(1-u)*q+u*u*e)
        elif op in ('closePath','endPath'): P.append(np.array(cur)/ch)
    if c=='Q': lo=min(p[:,1].min() for p in P); hi=max(p[:,1].max() for p in P); P=[(p-[0,lo])/(hi-lo) for p in P]          # its tail stands on the ground too
    O=[]
    for p in P:          # even steps, corners kept
        if np.allclose(p[0],p[-1]): p=p[:-1]
        q=[]
        for a,b in zip(p,np.roll(p,-1,0)):
            n=max(int(np.ceil(np.linalg.norm(b-a)/step)),1); q+=[a+(b-a)*k/n for k in range(n)]
        O.append(np.array(q))
    return O
def noise(p,seed=3):
    """soft stains, 0..1, by position"""
    if not hasattr(noise,'t'): r=np.random.default_rng(seed); a=sum(cv2.resize(r.standard_normal((n,n)).astype(np.float32),(1024,1024),interpolation=cv2.INTER_CUBIC)*w for n,w in ((16,1.),(40,.8),(100,.6),(260,.5))); noise.t=(a-a.min())/(a.max()-a.min())
    u=(p[...,0]*40)%1023; v=(p[...,1]*40)%1023; return noise.t[v.astype(int),u.astype(int)]
def letter(q,red):
    """triangles, normals, colours of one letter; local x right, y depth (front first), z up, metres"""
    cap=q['cap']; step=.055/cap; ol=outline(q['font'],q['c'],step); allp=np.concatenate(ol); x0,x1=allp[:,0].min(),allp[:,0].max(); R=420; m=np.zeros((int(1.3*R),int((x1-x0+.3)*R)),np.uint8); cv2.fillPoly(m,[np.int32((p-[x0-.15,-.15])*R) for p in ol],255)
    ch=.018; N=[]; I=[]; dt=cv2.distanceTransform(m,cv2.DIST_L2,5)/R
    def val(a,p): u=(p-[x0-.15,-.15])*R; return a[np.clip(u[:,1].astype(int),0,a.shape[0]-1),np.clip(u[:,0].astype(int),0,a.shape[1]-1)]
    for p in ol:
        t=np.roll(p,-1,0)-np.roll(p,1,0); n=np.stack([t[:,1],-t[:,0]],-1); n/=np.linalg.norm(n,axis=1,keepdims=True)+1e-9
        s=1 if (val(m,p+n*.012)>0).mean()<.5 else -1; N.append(n*s); I.append(p-n*s*ch)
    g=.10/cap; gx,gy=np.meshgrid(np.arange(x0,x1,g),np.arange(-.05,1.05,g)); gp=np.stack([gx.ravel()+ (gy.ravel()/g%2)*g*.25,gy.ravel()],-1); gp=gp[val(dt,gp)>ch+g*.45]; pts=np.concatenate(I+[gp]); D=Delaunay(pts).simplices; cen=pts[D].mean(1); D=D[val(dt,cen)>ch*.6]
    d=.085; V=[];Nn=[];C=[]; rng=np.random.default_rng(ord(q['c'])*1000+int((q['x']+40)*10)); ox=rng.uniform(0,30)
    base=lin(RED) if red else np.float32([.86,.85,.82]); side=base*.34 if red else np.float32([.40,.40,.41])
    def col(p,b): s=noise(p*[cap,cap]+ox); dirt=np.clip((s-.30)/.34,0,1); low=np.clip(p[:,1]*cap/.8,0,1); k=(.80+.20*dirt)*(.70+.30*low); return b[None]*k[:,None]
    cp=col(pts,base); tri=pts[D]; V.append(np.stack([tri[...,0],np.full(tri.shape[:2],-d),tri[...,1]],-1)); Nn.append(np.broadcast_to(np.float32([0,-1,0]),V[-1].shape)); C.append(cp[D])
    for p,i,n in zip(ol,I,N):
        p2,i2,n2=(np.roll(a,-1,0) for a in (p,i,n)); z=lambda a,y:np.stack([a[:,0],np.full(len(a),y),a[:,1]],-1); nn=lambda a,f:np.stack([a[:,0]*(1-f),np.full(len(a),-f),a[:,1]*(1-f)],-1)
        for a,b,c_,e,na,nb,cc in ((z(i,-d),z(i2,-d),z(p2,-d+ch),z(p,-d+ch),nn(n,.6),nn(n2,.6),base*1.05),(z(p,-d+ch),z(p2,-d+ch),z(p2,d),z(p,d),nn(n,0),nn(n2,0),side)):
            k1=col(p,cc); k2=col(p2,cc); V+= [np.stack([a,b,c_],1),np.stack([a,c_,e],1)]; Nn+=[np.stack([na,nb,nb],1),np.stack([na,nb,na],1)]; C+=[np.stack([k1,k2,k2],1),np.stack([k1,k2,k1],1)]
    V=np.concatenate(V).astype(np.float32); V[...,0]-=(x0+x1)/2; V*=cap; return V,np.concatenate(Nn).astype(np.float32),np.concatenate(C).astype(np.float32)
class Sign:
    def __init__(s,K=10):
        s.K=K; s.sc=Scene(W,H,sun=(-.60,-.62,.60),sun_rgb=(1.16,1.07,.92),sky_rgb=(.50,.57,.70),gnd_rgb=(.36,.33,.22),shadow=(3072,19.)); s.sc.c0=np.float32([-4,35,1.5]); s.L=[]
        for row,ls in json.load(open('projects/edit04/cl/sign.json')).items():
            for j,q in enumerate(ls):
                v,n,c=letter(q,row=='nick'); a=q['turn']; M=np.float32([[np.cos(a),-np.sin(a),0],[np.sin(a),np.cos(a),0],[0,0,1]]); v=v@M.T; n=n@M.T; s.L.append((row,j,len(ls),q,v,n,c))
        r=np.random.default_rng(5); s.rng=r; s.cr={}
        # blades of grass before the feet: a texture of upright spikes, one column per centimetre
        t=np.zeros(4096,np.float32)
        for _ in range(1100): a=r.integers(0,4096); w_=r.integers(3,8); h_=r.uniform(.2,1)**1.3; xs=np.arange(-w_,w_+1); t[(a+xs)%4096]=np.maximum(t[(a+xs)%4096],h_*(1-np.abs(xs)/(w_+1)))
        s.blade=t
        s.grass()
    def grass(s):
        """blades that stand before the feet of the letters"""
        from signpos import G
        r=np.random.default_rng(11); s.gr={}
        for row,j,n,q,*_ in s.L:
            m=int((34 if row!='follow' else 11)*(q['w']+.3)); x=q['x']+r.uniform(-.5,.5,m)*(q['w']+.25); y=q['y']+(x-q['x'])*np.tan(q['turn'])-.085*q['cap']-.03-r.uniform(0,1,m)**2.4*.8; z=np.maximum(G(x,y),q['z']-.5)-.05; h=r.uniform(.14,.50,m)*(1 if row!='follow' else .8); w=r.uniform(.022,.045,m); a=r.uniform(-.45,.45,m)*h; b=r.uniform(-.2,.1,m)*h; ok=np.isfinite(z)
            o=np.stack([x,y,z],-1); p0=o+np.stack([-w,0*w,0*w],-1); p1=o+np.stack([w,0*w,0*w],-1); m0=o+np.stack([a*.35-w*.7,b*.3,h*.55],-1); m1=o+np.stack([a*.35+w*.7,b*.3,h*.55],-1); t=o+np.stack([a,b,h],-1)
            d=np.float32([[.20,.20,.030]])*r.uniform(.7,1.2,(m,1)); e=np.float32([[.62,.57,.12]])*r.uniform(.75,1.15,(m,1))*np.stack([np.ones(m),r.uniform(.86,1.04,m),r.uniform(.6,1.6,m)],-1); k=(d+e)/2
            V=np.concatenate([np.stack([p0,p1,m1],1)[ok],np.stack([p0,m1,m0],1)[ok],np.stack([m0,m1,t],1)[ok]]).astype(np.float32); C=np.concatenate([np.stack([d,d,k],1)[ok],np.stack([d,k,k],1)[ok],np.stack([k,k,e],1)[ok]]).astype(np.float32); s.gr[row,j]=(V,C,np.concatenate([o[ok][:,None]]*3).astype(np.float32))
    def blades(s,i):
        V=[];C=[]
        for row,j,n,q,*_ in s.L:
            u=min(up(row,j,n,i)*1.6,1)
            if u>.02: v,c,o=s.gr[row,j]; V.append(o+(v-o)*np.float32([1,1,u])); C.append(c)
        return (np.concatenate(V),np.concatenate(C)) if V else None
    def dust(s,i,o,cam):
        """a low cloud where the ground breaks"""
        C,R,f=cam; C=np.asarray(C); R=np.asarray(R)
        if not hasattr(s,'nz'): r=np.random.default_rng(2); s.nz=[cv2.GaussianBlur(cv2.resize(r.uniform(0,1,(9,9)).astype(np.float32),(128,128),interpolation=cv2.INTER_CUBIC),(0,0),3) for _ in range(6)]; yy,xx=np.mgrid[-1:1:128j,-1:1:128j]; s.disc=np.clip(1-(xx**2+yy**2),0,1)**1.3
        A=np.zeros((H//2,W//2),np.float32)
        for row,j,n,q,*_ in s.L:
            t=(i-(F(IN[row][0])+BEAT*IN[row][1]*j/max(n-1,1)+1))/60
            if not 0<t<.75: continue
            r=np.random.default_rng(len(row)*100+j); big=1.5 if row=='nick' else 1.
            for k in range(5):
                x=q['x']+(k/4-.5)*q['w']*1.1+r.normal(0,.15)+r.normal(0,.5)*t; e=1-(1-t/.75)**2; rad=(.30+.75*e)*big*r.uniform(.8,1.2); X=np.array([x,q['y']-.5-.5*e,q['z']+.10+rad*.35+.25*e]); c=R@(X-C); u,v=W/2+f*c[0]/c[2],H/2+f*RY*c[1]/c[2]; px=rad*f/c[2]; a=.72*(1-t/.75)**1.6*min(t/.03,1); x0,x1,y0,y1=(u-px)/2,(u+px)/2,(v-px*.8)/2,(v+px*.8)/2; ix0,ix1,iy0,iy1=int(max(x0,0)),int(min(x1,W/2)),int(max(y0,0)),int(min(y1,H/2))
                if ix1-ix0<2 or iy1-iy0<2: continue
                gx,gy=np.meshgrid((np.arange(ix0,ix1)+.5-x0)/(x1-x0)*127,(np.arange(iy0,iy1)+.5-y0)/(y1-y0)*127); sp=cv2.remap(s.disc.astype(np.float32)*np.clip(s.nz[(k+j)%6]*1.7-.25,0,1),gx.astype(np.float32),gy.astype(np.float32),cv2.INTER_LINEAR)*a; B=A[iy0:iy1,ix0:ix1]; A[iy0:iy1,ix0:ix1]=B+sp*(1-B)
        if A.max()<=0: return o
        a=cv2.resize(A,(W,H),interpolation=cv2.INTER_LINEAR)[...,None]; return o*(1-a)+np.float32([176,205,222])*a
    def pose(s,i):
        P=[]
        for row,j,n,q,v,no,c in s.L:
            u0,u1=up(row,j,n,i-.25),up(row,j,n,i+.25)
            if max(u0,u1)<=0: continue
            h=q['cap']*1.04+.35; o=np.float32([q['x'],q['y'],q['z']]); P.append((v+o-np.float32([0,0,(1-u0)*h]),no,c,v+o-np.float32([0,0,(1-u1)*h]),row,j,n,q))
        return P
    def crumbs(s,i):
        """earth thrown up where a letter breaks through"""
        V=[];N=[];C=[];V2=[]
        for row,j,n,q,*_ in s.L:
            t0=F(IN[row][0])+BEAT*IN[row][1]*j/max(n-1,1)+1; t=(i-t0)/60
            if not 0<t<1.1: continue
            k=(row,j)
            if k not in s.cr:
                r=np.random.default_rng(len(row)*1000+j*17); m=int(26*q['w']/2.5*(1.6 if row=='nick' else 1)); s.cr[k]=(np.stack([q['x']+r.uniform(-.5,.5,m)*q['w'],q['y']+r.uniform(-.5,-.15,m),q['z']+r.uniform(0,.2,m)],-1),np.stack([r.normal(0,.9,m),r.uniform(-2.,-.2,m),r.uniform(1.6,5.2,m)*(1.25 if row=='nick' else .9)],-1),r.uniform(.04,.15,m)*(1.25 if row=='nick' else 1),r.standard_normal((m,4,3)),r.uniform(.5,1.1,m))
            p,ve,sz,sh,br=s.cr[k]; f=np.int32([[0,1,2],[0,2,3],[0,3,1],[1,3,2]])
            def at(tt): c=p+ve*tt+np.array([0,0,-4.9])*tt*tt; return c[:,None]+sh*sz[:,None,None]*.6
            a=at(t); b=at(t+1/120); ok=a[:,0,2]>q['z']-.5; T=a[ok][:,f].reshape(-1,3,3); V.append(T); V2.append(b[ok][:,f].reshape(-1,3,3)); nn=np.cross(T[:,1]-T[:,0],T[:,2]-T[:,0]); nn/=np.linalg.norm(nn,axis=1,keepdims=True)+1e-9; N.append(np.repeat(nn[:,None],3,1)); C.append(np.broadcast_to((np.float32([.36,.28,.17])[None]*br[ok][:,None]).repeat(4,0)[:,None],T.shape))
        if not V: return None
        return [np.concatenate(a).astype(np.float32) for a in (V,N,C,V2)]
    def draw(s,i,o,Z,cam):
        C,R,f=cam; P=s.pose(i); cr=s.crumbs(i); gr=s.blades(i)
        if gr is None: return o
        gv,gc=gr; gn=np.broadcast_to(np.float32([-.2,-.75,.62]),gv.shape); iz=Z.astype(np.float32); Z=np.where(Z>0,1/np.maximum(Z,1e-4),999.).astype(np.float32); x,y=np.meshgrid(np.arange(W)+.5,np.arange(H)+.5); d=np.stack([(x-W/2)/f,(y-H/2)/(f*RY),np.ones((H,W))],-1).astype(np.float32)@np.asarray(R,np.float32); X=C[0]+d[...,0]*Z; Y=C[1]+d[...,1]*Z
        bl=s.blade[((X*62)%4096).astype(int)]; zs=iz*(1+.0085*bl*(Z<46)); c=(np.asarray(C,np.float32),np.asarray(R,np.float32),f,f*RY,W/2,H/2)
        v=np.concatenate([gv]+[p[0] for p in P]+([cr[0]] if cr else [])).astype(np.float32); n=np.concatenate([gn]+[p[1] for p in P]+([cr[1]] if cr else [])).astype(np.float32); cc=np.concatenate([gc]+[p[2] for p in P]+([cr[2]] if cr else [])).astype(np.float32); v2=np.concatenate([gv]+[p[3] for p in P]+([cr[3]] if cr else [])).astype(np.float32)
        above=v[...,2].max(1)>-3; v,n,cc,v2=v[above],n[above],cc[above],v2[above]; v=np.ascontiguousarray(v); lit=s.sc.light(v,np.ascontiguousarray(n),np.ascontiguousarray(cc),C,back=.1,bias=.06); g=s.sc.ground(iz,c,step=1,bias=.10); g=cv2.GaussianBlur(np.where((Z>0)&(Z<46),g,1),(0,0),1.3); sh=1-(1-g)[...,None]*np.float32([.50,.56,.62]); o=o*sh
        col,cov,_=s.sc.frame([(v,lit,np.ascontiguousarray(v2))],[c]*s.K,zs,soft=1.0005); a=cov[...,None]; px=srgb(col/np.maximum(a,1e-4))[...,::-1]; return s.dust(i,o*(1-a)+px*a,cam)
if __name__=='__main__':
    import time
    from endcam import End; from endpath import cam
    E=End(); t=time.time(); S=Sign(); print('letters %.1fs'%(time.time()-t),sum(len(l[4]) for l in S.L),'triangles'); O=[]
    for i in map(int,sys.argv[2:]):
        t=time.time(); c=cam(i); o,Z=E.view(*c,0.); t1=time.time(); o=S.draw(i,o,Z,c); print(i,'%.2f + %.2f s'%(t1-t,time.time()-t1)); o=np.clip(o,0,255).astype(np.uint8); cv2.imwrite(f'projects/edit04/tmp/s_{i}.png',o); O.append(cv2.resize(o,(960,540),interpolation=cv2.INTER_AREA) if len(sys.argv)>3 else o)
    if len(O)%2 and len(O)>1: O.append(O[0]*0)
    cv2.imwrite(sys.argv[1],np.vstack([np.hstack(O[k:k+2]) for k in range(0,len(O),2)]),[1,92])
