"""New Year over the island: every kill is a salvo, the last one writes the year. python salute.py out.png [scale]"""
import sys,os,cv2,math,time,numpy as np; sys.path[:0]=['projects/film02','.']; from studio.world import World,camera
from PIL import Image,ImageDraw,ImageFont
S='projects/<name>/lab/'; sc=float(sys.argv[2]) if len(sys.argv)>2 else 1.; W,H=int(1920*sc)//4*4,int(1080*sc)//4*4
CAM=dict(x=0.,y=-9300.,alt=1500.,pitch=-4.2,yaw=0.,fov=52.); c=camera(CAM,W).astype(np.float64)
def proj(P): v=np.asarray(P,float)-c[:3]; d=v@c[3:6]; return np.stack([v@c[6:9]/d/c[12]+W/2,H/2-v@c[9:12]/d/c[12]],-1),d
rng=np.random.default_rng(12)
def burst(B,R,n,col,col2=None,age=.8,drop=.16):
    """sparks of one shell: head and tail of every spark in metres, colour, strength"""
    u=rng.normal(0,1,(n,3)); u/=np.linalg.norm(u,axis=1,keepdims=True); sp=rng.uniform(.90,1.05,n)[:,None]; f=lambda a:1-np.exp(-3.1*a); tr=[]
    for k in range(9): a=age*(1-.42*(1-k/8)); tr.append(B+u*sp*R*f(a)/f(1.)-np.array([0,0,1])*R*drop*a*a*2.2)
    return np.stack(tr,1),np.where((rng.random(n)<.22)[:,None],np.array(col2 or col)[None],np.array(col)[None]),rng.uniform(.5,1.25,n)
def draw(T,trs,q,mirror=False,ks=1.):
    for tr,col,st in trs:
        P=tr.reshape(-1,3).copy()
        if mirror: P[:,2]*=-1
        p,d=proj(P); p=p.reshape(tr.shape[0],tr.shape[1],2); d=d.reshape(tr.shape[:2]); L=np.zeros_like(T)
        for i in range(len(p)):
            for k in range(tr.shape[1]-1):
                a=((k+1)/(tr.shape[1]-1))**2.1*st[i]*ks; cv2.line(L,tuple(int(v*q*16) for v in p[i,k]),tuple(int(v*q*16) for v in p[i,k+1]),tuple(float(v*a) for v in col[i]),max(int(round(1.25*sc*q)),1),cv2.LINE_8,4)
            if k==tr.shape[1]-2: cv2.circle(L,tuple(int(v*q*16) for v in p[i,-1]),int(1.7*sc*q*16),tuple(float(v*2.4*st[i]*ks) for v in col[i]),-1,cv2.LINE_8,4)
        T+=L
if __name__=='__main__':
    t0=time.time(); w=World(S+'world_gold'); im=w.frame([CAM]*3,W,H,clouds=-3.,haze=1.0e-5,seed=3,exposure=1.05,puffs=[]); A=(im.astype(np.float32)/255)**2.2; print('island %.1fs'%(time.time()-t0),flush=True)
    x,y=np.meshgrid(np.arange(W)+.5-W/2,-(np.arange(H)+.5-H/2)); d=c[3:6]+x[...,None]*c[12]*c[6:9]+y[...,None]*c[12]*c[9:12]; dz=d[...,2]; sky=dz>-1.5e-3*np.linalg.norm(d,axis=-1); n=w.h.shape[0]; t=np.where(sky,1.,-c[2]/np.minimum(dz,-1e-4)); hit=np.zeros((H,W),bool); far=np.where(sky,60000.,t)
    # march to the hills
    hz=lambda X,Y:np.maximum(cv2.remap(w.h,((X+w.half)/(2*w.half)*n).astype(np.float32),((w.half-Y)/(2*w.half)*n).astype(np.float32),cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,borderValue=0),0)
    T0=np.full((H,W),5000.,np.float32); done=np.zeros((H,W),bool)
    for _ in range(170):
        X=c[0]+d[...,0]*T0; Y=c[1]+d[...,1]*T0; Zr=c[2]+dz*T0; h=hz(X,Y); hit_=(Zr<h+.5)&~done; done|=hit_|(T0>14500); T0=np.where(done,T0,T0+np.clip((Zr-h)*1.2,14.,220.))
    X=c[0]+d[...,0]*T0; Y=c[1]+d[...,1]*T0; h=hz(X,Y); land=(h>.4)&(T0<14500)&(c[2]+dz*T0<h+40); sea=~sky&~land; Xs=c[0]+d[...,0]*t; Ys=c[1]+d[...,1]*t; X=np.where(land,X,Xs); Y=np.where(land,Y,Ys); print('march %.1fs'%(time.time()-t0),flush=True)
    gx,gy=np.gradient(cv2.GaussianBlur(w.h,(0,0),1.),w.half*2/n)[::-1]; nx=-cv2.remap(gx,((X+w.half)/(2*w.half)*n).astype(np.float32),((w.half-Y)/(2*w.half)*n).astype(np.float32),cv2.INTER_LINEAR); ny=cv2.remap(gy,((X+w.half)/(2*w.half)*n).astype(np.float32),((w.half-Y)/(2*w.half)*n).astype(np.float32),cv2.INTER_LINEAR); nn=1/np.sqrt(nx*nx+ny*ny+1)
    # night: the sky, stars, the dark island and sea
    e=np.clip(dz/np.linalg.norm(d,axis=-1),0,1); N=np.zeros((H,W,3),np.float32); N[:]=np.float32([.006,.011,.040]); k=np.exp(-e*8.5)[...,None]; N=N*(1-k)+np.float32([.105,.070,.150])*k; st=rng.random((H,W)); s=np.where((st>1-.00055)&sky,rng.uniform(.1,1.,(H,W)),0).astype(np.float32); s=cv2.GaussianBlur(s,(0,0),.7*max(sc,.5))*3; N+=s[...,None]*np.float32([.8,.88,1.])*np.clip(e*9,0,1)[...,None]
    g=A.mean(2,keepdims=True); alb=np.clip(g+(A-g)*.9,0,1); base=np.clip(alb-.05,0,1)*np.float32([.050,.090,.210])*.9; seaC=np.float32([.006,.014,.040])*np.ones_like(A); fr=np.clip(1-np.abs(dz)/np.linalg.norm(d,axis=-1),0,1)**6
    I=np.where(sky[...,None],N,np.where(land[...,None],base,seaC+np.float32([.050,.042,.100])*fr[...,None]*.7))
    # lights in the towns
    TW=[(330,1050,240),(-640,-60,330),(-2300,1560,520),(1420,1880,420),(-420,1500,240),(3250,-560,260),(470,-2330,430),(2230,-2010,260),(1700,2830,240),(-330,2900,240),(-2600,-1960,300),(-2250,140,200),(3080,900,240),(2150,-470,260)]; lamp=np.zeros((H,W,3),np.float32); G=np.zeros((H,W),np.float32)
    for a,b,r in TW:
        P=np.stack([a+rng.normal(0,r*.55,60),b+rng.normal(0,r*.55,60)],1); z=hz(P[:,:1].astype(np.float32),P[:,1:].astype(np.float32))[:,0]; ok=z>.6; q,dd=proj(np.concatenate([P,z[:,None]+9],1)[ok]) if ok.any() else (np.zeros((0,2)),0)
        for (u,v) in q: cv2.circle(lamp,(int(u*16),int(v*16)),int(rng.uniform(.8,1.5)*sc*16),(1.6*rng.uniform(.5,1),1.05*rng.uniform(.5,1),.45),-1,cv2.LINE_AA,4)
        G+=np.exp(-((X-a)**2+(Y-b)**2)/(2*(r*.9)**2)).astype(np.float32)*land
    I=I+alb*G[...,None]*np.float32([.9,.52,.2])*.55
    GO,RO,VI,TE,WH=(1.5,.92,.36),(1.5,.34,.46),(.82,.42,1.6),(.30,1.15,1.10),(1.3,1.15,.95)
    B=[((-3300,900,1900),760,230,GO,WH,.80),((3350,300,2050),820,250,VI,WH,.78),((-2050,-900,1180),430,150,TE,WH,.62),((2150,-1500,1150),430,150,RO,GO,.66),((-4600,2600,2700),700,190,RO,GO,.92),((4750,2700,2850),700,190,GO,WH,.95),((300,-2300,820),260,110,GO,WH,.45)]
    trs=[burst(np.array(b,float),R,n_,a,b2,age) for b,R,n_,a,b2,age in B]
    # the year, written by sparks
    f=ImageFont.truetype(S+'fonts/Unbounded.ttf',300); f.set_variation_by_axes([800]); im=Image.new('L',(1500,420)); dr=ImageDraw.Draw(im); bb=f.getbbox('2027'); dr.text((750-(bb[0]+bb[2])/2,210-(bb[1]+bb[3])/2),'2027',255,font=f); g_=np.array(im)>128; ys,xs=np.where(g_); ed=cv2.dilate(g_.astype(np.uint8),np.ones((9,9)))-cv2.erode(g_.astype(np.uint8),np.ones((9,9))); wgt=(.35+1.6*ed[ys,xs]).astype(float); o=rng.choice(len(ys),2600,p=wgt/wgt.sum(),replace=False); U=(xs[o]-750)/1500*5400; V=(210-ys[o])/1500*5400+2250; Q=np.stack([U,np.full(len(o),700.)+rng.normal(0,30,len(o)),V],1); v=np.stack([rng.normal(0,16,len(o)),rng.normal(0,16,len(o)),-np.abs(rng.normal(46,26,len(o)))],1); yr=np.stack([Q-v*(1-k/5)*-1.*1. if False else Q+v*(-(1-k/5)*-1.)*-1. for k in range(6)],1)
    trs.append((yr,np.where((rng.random(len(o))<.3)[:,None],np.array([[1.5,1.25,.85]]),np.array([[1.45,.86,.30]])),rng.uniform(.35,1.1,len(o))))
    # their light on the land and the sea
    for (b,R,n_,a,b2,age) in B+[((0,700,2250),1500,0,(1.45,.9,.35),None,.8)]:
        lx,ly,lz=b[0]-X,b[1]-Y,b[2]-np.where(land,h,0); D2=lx*lx+ly*ly+lz*lz; il=1/np.sqrt(D2); nl=np.clip((nx*lx+ny*ly+lz)*il*nn,0,1); E=nl*(R*1.9)**2/(D2+(R*.6)**2)*(1.25-.6*age); I=I+(alb*.62*land[...,None]*(1.-.45*np.clip((T0-7000)/6000,0,1))[...,None]+np.float32([.012,.016,.022])*sea[...,None])*E[...,None]*np.array(a,np.float32)
    q=2; Tt=np.zeros((H*q,W*q,3),np.float32); draw(Tt,trs,q); Tt=cv2.resize(Tt,(W,H),interpolation=cv2.INTER_AREA)
    M=np.zeros((H,W,3),np.float32); draw(M,trs,1,True,.9); r=np.random.default_rng(4); wv=cv2.GaussianBlur(r.normal(0,1,(H,W)).astype(np.float32),(0,0),sigmaX=9*sc,sigmaY=1.1*sc); wv/=wv.std(); yy,xx=np.mgrid[0:H,0:W].astype(np.float32); M=cv2.GaussianBlur(M,(0,0),sigmaX=3.*sc+.3,sigmaY=20*sc); M=cv2.remap(M,xx+wv*5*sc,yy+wv*9*sc,cv2.INTER_LINEAR); M*=(1+.55*wv)[...,None].clip(.1,3); I=I+M*sea[...,None]*(.45+.9*fr)[...,None]
    vis=np.where(land,0.,1.)[...,None]; smoke=sum(cv2.GaussianBlur(Tt,(0,0),s*sc)*k for s,k in ((3,.55),(9,.55),(28,.60),(80,.55))); I=I+lamp+cv2.GaussianBlur(lamp,(0,0),5*sc)*.8+Tt*1.5+smoke*.50
    I=1-np.exp(-I*1.75); g=I.mean(-1,keepdims=True); I=np.clip(g+(I-g)*1.12,0,1)**(1/2.2); cv2.imwrite(sys.argv[1],np.clip(I[...,::-1]*255+r.normal(0,1.2,(H,W,1)),0,255).astype(np.uint8)); print('done %.1fs'%(time.time()-t0))
