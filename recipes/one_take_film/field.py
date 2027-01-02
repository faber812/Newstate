"""The still world of the fight seen by any camera, from many recorded frames of both men (buttons and cars cut out).
F=Field('p2',[('a',456),('b',1206)...]); im,cov=F.view(C,R,f)   film picture 1920x1080, stretched like the recording"""
import sys,cv2,numpy as np; sys.path[:0]=['projects/bad05','.']
from duel import Duel,RY,FB,CB
from depth5 import source
from mesh5 import raster
import os
# buttons, film points 1920x1080
HA=[(40,0,480,62),(560,0,1500,132),(950,448,972,490),(884,530,934,550),(986,530,1040,550),(950,532,972,550),(944,584,978,632),(1100,60,1260,150),(1640,0,1760,60),(1830,110,1905,410),(125,440,570,600),(50,525,320,705),(1160,325,1260,435),(1050,450,1145,650),(1180,505,1440,645),(1385,405,1470,495),(1580,395,1685,530),(1525,490,1620,600),(1700,535,1780,625),(1600,845,1790,1060),(120,880,1500,1080),(725,815,890,1050),(915,820,1180,925),(520,800,625,915),(685,655,1235,745),(930,440,985,620)]
HB=[(0,0,884,58),(330,58,660,175),(0,255,110,410),(120,620,220,760),(110,780,260,900),(300,780,590,885),(0,875,884,942),(560,215,640,310),(590,430,800,580),(560,370,660,430),(640,70,800,110),(770,600,860,720),(700,330,790,420)]
def holes(c,k,cars=True):
    """1 = not the world: buttons, cars, men (size of the source picture)"""
    if c=='a':
        m=np.zeros((1080,1920),np.uint8)
        for x0,y0,x1,y1 in HA: m[y0:y1,x0:x1]=1
        if cars:
            if k<=418: m[345:,730:1190]=1
            else: m[600:,500:1290]=1
            if k>=486: m[560:1080,0:520]=1
        return cv2.resize(m,(1920,884),interpolation=cv2.INTER_NEAREST)
    m=np.zeros((942,884),np.uint8)
    for x0,y0,x1,y1 in HB: m[y0:y1,x0:x1]=1
    if cars:
        q=np.zeros((942,884),np.uint8)
        if k<1181: q[500:,240:640]=1; q[400:,560:884]=1
        elif k<1200: q[540:,230:640]=1; q[400:800,330:740]=1
        elif k<1256: q[500:,220:660]=1; q[410:800,330:680]=1
        m|=q
    return cv2.resize(m,(1080,942),interpolation=cv2.INTER_NEAREST)
def lens(f):
    """f or (f,cx,cy) in film points of a 1920x1080 picture"""
    return (f,960.,540.) if np.isscalar(f) else tuple(f)
class Field:
    def __init__(s,place,src,W=None,pic=None):
        s.W=W or Duel(place); s.S=[]
        for c,k in src:
            f=source(c,k) if pic is None or pic(c,k) is None else pic(c,k); inv=np.load(f'projects/bad05/trk/{place}/z/{c}_{k:05d}.npy').astype(np.float32); C,R,fl=s.W.cam(c,k); h,w=inv.shape; u=(np.arange(w)+.5)*2-.5; v=(np.arange(h)+.5)*2-.5; u,v=np.meshgrid(u,v); z=1/np.maximum(inv,1e-3)
            cx,cy=(960.,442.) if c=='a' else CB; q=np.stack([(u-cx)/fl*z,(v-cy)/fl*z,z],-1).astype(np.float32); P=(q@R+C).astype(np.float32); hl=holes(c,k); e=cv2.dilate(hl,np.ones((9,9),np.uint8)); _o=1-cv2.morphologyEx(np.pad(1-e,40),cv2.MORPH_OPEN,np.ones((75,75),np.uint8))[40:-40,40:-40]; _h=int(e.shape[0]*.52); e[_h:]=_o[_h:]
            ok=np.ones((h,w),bool); b=6; ok[:b]=ok[-b:]=False; ok[:,:b]=ok[:,-b:]=False; s.S.append(dict(c=c,k=k,f=f,P=P,U=u.astype(np.float32),V=v.astype(np.float32),ok=ok,sk=cv2.resize((inv<=2e-3).astype(np.float32),(f.shape[1],f.shape[0])),good=cv2.GaussianBlur((1-e).astype(np.float32),(0,0),3)*(e==0),R=R,C=C,fl=fl,gain=None))
    def one(s,q,C,R,f,W=1920,H=1080,jump=1.35):
        p=((q['P']-C.astype(np.float32))@R.T.astype(np.float32)).astype(np.float32); z=p[...,2]; zz=np.where(z>.03,z,1.); k=W/1920; fx,px,py=lens(f); X=np.where(z>.03,px*k+fx*k*p[...,0]/zz,-1e5).astype(np.float32); Y=np.where(z>.03,py*k+fx*k*RY*p[...,1]/zz,-1e5).astype(np.float32)
        zb=np.zeros((H,W),np.float32); ub=np.full((H,W),-9.,np.float32); vb=np.full((H,W),-9.,np.float32); raster(X,Y,z.astype(np.float32),q['U'],q['V'],q['ok']&(z>.03),W,H,zb,ub,vb,jump)
        im=cv2.remap(q['f'],ub,vb,cv2.INTER_CUBIC,borderMode=cv2.BORDER_REPLICATE).astype(np.float32); g=cv2.remap(q['good'],ub,vb,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)*(zb>0)
        return im,g,zb,ub,vb
    def skymap(s,step=.05):
        """sky colour by direction: yaw (deg) across, pitch down; from all sources, buttons left out"""
        W_=int(360/step); H_=int(50/step); A=np.zeros((H_,W_,3),np.float32); B=np.zeros((H_,W_),np.float32); yy=45-(np.arange(H_)+.5)*step
        for q in s.S:
            yaw=np.degrees(np.arctan2(q['R'][2,0],q['R'][2,1])); xs=np.arange(int((yaw-46)/step),int((yaw+46)/step)); a=np.radians((xs+.5)*step); p=np.radians(yy); d=np.stack([np.sin(a)[None]*np.cos(p)[:,None],np.cos(a)[None]*np.cos(p)[:,None],np.repeat(np.sin(p)[:,None],len(xs),1)],-1).astype(np.float32); c=d@q['R'].T.astype(np.float32); z=np.maximum(c[...,2],1e-3); cx,cy=(960.,442.) if q['c']=='a' else CB; u=(cx+q['fl']*c[...,0]/z).astype(np.float32); v=(cy+q['fl']*c[...,1]/z).astype(np.float32)
            m=cv2.remap(q['sk'],u,v,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)*cv2.remap(q['good'],u,v,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)*(c[...,2]>.1); im=cv2.remap(q['f'],u,v,cv2.INTER_LINEAR).astype(np.float32); m=m*(m>.9); X=xs%W_; A[:,X]+=im*m[...,None]; B[:,X]+=m
        return A,B
    def sky(s,C,R,f,W=1920,H=1080):
        """smooth sky for a film picture: the average colour by direction with the gaps closed softly"""
        if not hasattr(s,'_sky'):
            A,B=s.skymap(.1); k=[(3,1),(9,.05),(30,.003),(90,1e-4),(200,1e-6)]; N=np.zeros_like(A); D=np.zeros_like(B)
            for sg,w in k: N+=cv2.GaussianBlur(A,(0,0),sg)*w; D+=cv2.GaussianBlur(B,(0,0),sg)*w
            s._sky=(N/np.maximum(D,1e-12)[...,None]).astype(np.float32)
        k=W/1920; fx,px,py=lens(f); x=(np.arange(W)+.5-px*k)/(fx*k); y=(np.arange(H)+.5-py*k)/(fx*k*RY); x,y=np.meshgrid(x,y); d=np.stack([x,y,np.ones_like(x)],-1)@R; d/=np.linalg.norm(d,axis=-1,keepdims=True); yaw=np.degrees(np.arctan2(d[...,0],d[...,1]))%360; pit=np.degrees(np.arcsin(np.clip(d[...,2],-1,1))); return cv2.remap(s._sky,(yaw/.1-.5).astype(np.float32),np.clip((45-pit)/.1-.5,0,499).astype(np.float32),cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP)
    def view(s,C,R,f,W=1920,H=1080,use=None,prefer=None,power=3.):
        """many recorded frames -> the still world from here.  prefer(q) gives a weight to a source"""
        n=0; I=[];G=[];Z=[]
        for q in s.S:
            if use is not None and not use(q): continue
            w0=1. if prefer is None else prefer(q)
            if w0<=0: continue
            im,g,zb,ub,vb=s.one(q,C,R,f,W,H)
            if (g>.05).mean()<.002: continue
            if q['gain'] is not None: im=q['gain'](im)
            # a picture magnified a lot is soft: it counts less
            du=np.abs(cv2.Sobel(ub,cv2.CV_32F,1,0,ksize=1))/2+1e-3; dv=np.abs(cv2.Sobel(vb,cv2.CV_32F,0,1,ksize=1))/2+1e-3; sh=np.clip(np.minimum(du,dv*1.2)*1920/W*1.,.08,1.); g=g*w0*cv2.blur(sh.astype(np.float32),(9,9)); I.append(im);G.append(g);Z.append(zb)
        I=np.stack(I);G=np.stack(G);Z=np.stack(Z); ok=G>.01
        # the distance most sources agree on (weighted median): others look at something in front of it or past an edge
        L=np.log(np.maximum(Z,1e-6)); o=np.argsort(np.where(ok,L,99.),0); Ls=np.take_along_axis(L,o,0); Gs=np.take_along_axis(np.where(ok,G,0),o,0); cs=np.cumsum(Gs,0); half=cs[-1]*.5; k=np.argmax(cs>=half[None],0); med=np.take_along_axis(Ls,k[None],0)[0]
        agree=np.exp(-(np.abs(L-med)/.22)**2); w=(G*agree*ok)**power; sw=w.sum(0); out=(I*w[...,None]).sum(0)/np.maximum(sw,1e-12)[...,None]; cov=(G*agree*ok).max(0); return out.astype(np.float32),cov,np.exp(med)*(cov>.01)
if __name__=='__main__':
    import time
    from hisview import R as turn
    A=[('a',k) for k in (440,444,448,452,456,459,461,466)]; B=[('b',k) for k in (1188,1193,1198,1206,1216,1226,1238,1248)]; F=Field('p2',A+B); C,R,f=F.W.cam('b',1206); Rv=turn(16).T@R; O=[]
    for q in F.S:
        t=time.time(); im,g,zb,_,_=F.one(q,C,Rv,1004.,960,540); o=np.clip(im*(.35+.65*(g[...,None]>.5)),0,255).astype(np.uint8); o[zb==0]=(120,0,120); cv2.putText(o,f"{q['c']} {q['k']}  {time.time()-t:.2f}s",(10,40),0,1,(0,255,255),2); O.append(cv2.resize(o,(640,360),interpolation=cv2.INTER_AREA))
    cv2.imwrite('projects/bad05/tmp/fld.jpg',np.vstack([np.hstack(O[i:i+4]) for i in range(0,16,4)]),[1,88])
