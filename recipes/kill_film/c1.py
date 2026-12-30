"""Scene 1: the first kill blooms."""
import sys,numpy as np,cv2,time; sys.path[:0]=['projects/film02','.']; import geo
from studio.video import frames
from studio.raster import Scene
from studio.bloom import Field,Burst
SRC='projects/drop01/src.mp4'
def world(scale=.5):
    G=geo.Geo('c1'); cam=G.cam(5.3); q=G.proj(G.P,cam); m=(q[:,2]>0)&(q[:,0]>980)&(q[:,0]<1480)&(q[:,1]>660)&(q[:,1]<1000)&~((q[:,0]>1300)&(q[:,1]<760)); P=G.P[m]; rng=np.random.default_rng(1); up0=-G.R.mean(0)[1]; best=(0,)
    for _ in range(3000):
        a,b,c=P[rng.choice(len(P),3,False)]; n=np.cross(b-a,c-a); l=np.linalg.norm(n)
        if l<1e-9: continue
        n/=l; n=n if n@up0>0 else -n
        if n@up0<.8: continue
        s=(np.abs((P-a)@n)<.06).sum()
        if s>best[0]: best=(s,n,a)
    s,n,a=best; I=np.abs((P-a)@n)<.08; c=P[I].mean(0); vt=np.linalg.svd(P[I]-c)[2]; n=vt[2]*np.sign(vt[2]@up0)
    C,R,fx,fy,cx,cy=G.cam(5.9); d=R.T@np.array([(975-cx)/fx,(578-cy)/fy,1.]); o=C+d*(((c-C)@n)/(d@n)); return G.frame(n,o,R[2],scale)
def ground_at(cam,px,py):
    C,R,fx,fy,cx,cy=cam; d=R.T@np.array([(px-cx)/fx,(py-cy)/fy,1.]); return C+d*(-C[2]/d[2])
lin=lambda a:(np.asarray(a,np.float32)/255)**2.2
srgb=lambda a:np.clip(a,0,1)**(1/2.2)*255
if __name__=='__main__':
    S='projects/film02/lab/'; G=world(); print('camera at 5.9',G.cam(5.9)[0].round(2),'at 6.05',G.cam(6.05)[0].round(2)); t=5.95; cam=G.cam(t); f=next(frames(SRC,1920,1080,t-.004,1,fps=60)); T=time.time()
    F=Field((0,0,0),7.5,flowers=15,grass=30,t_grow=0,t_turn=1.0,speed=11); v,n,c=F.at(float(sys.argv[1]) if len(sys.argv)>1 else 2.,cam[0]); print('triangles',len(v),'%.2fs'%(time.time()-T)); T=time.time()
    sc=Scene(1920,1080,sun=(-.55,-.45,.75)); sc.c0=np.array([0,0,0],np.float32); sh=sc.light(v,n,c,cam[0]); print('light %.2fs'%(time.time()-T)); T=time.time()
    zs=np.zeros((1080,1920),np.float32); col,cov=sc.frame([(v,sh,cam)]*8,zs); print('draw %.2fs'%(time.time()-T)); T=time.time()
    C,R,fx,fy,cx,cy=cam; yy,xx=np.mgrid[0:1080,0:1920]; d=np.stack([(xx+.5-cx)/fx,(yy+.5-cy)/fy,np.ones_like(xx,float)],-1)@R; z=-C[2]/np.minimum(d[...,2],-1e-4); iz=np.where((d[...,2]<-.02)&(z<60),1/z,0).astype(np.float32); g=cv2.resize(sc.ground(iz,cam),(1920,1080)); print('ground %.2fs'%(time.time()-T))
    A=cov[...,None]; o=lin(f)*(1-A)*(.35+.65*g[...,None])+col*.95; cv2.imwrite(S+'t/b1.jpg',srgb(o)[...,::-1].astype(np.uint8),[1,92])
def when(n=151,full=26,slow=.030,ease=20):
    """source frame of every film frame after the hit: he falls at full speed (whole recorded frames), then the time almost stands"""
    q=[318.]                                                         # the recording's own join starts at 357.5: not beyond that
    for i in range(1,n): u=min(max((i-.5-full)/ease,0),1); q.append(q[-1]+slow+(1-slow)*(1-u*u*(3-2*u)))
    return np.array(q)/60
KNOB=[(0,526,797),(20,510,793),(40,492,785),(60,480,770),(80,468,745),(96,448,700),(112,470,705),(126,498,725),(150,505,735)]
def fix(t,c,iz,ground,k):
    """the minimap and the weapon panel: grass from beside them, the coat carried on downwards; the thumb mark goes"""
    if k<=0: return c,iz,ground
    P=[(686,705,932,1080),(926,778,1242,1080),(560,1035,690,1080)]; src=c[700:925,1262:1482]; tile=np.concatenate([src,src[:,::-1]],1); tile=np.concatenate([tile,tile[::-1]],0); m=np.zeros((1080,1920),np.float32); F=c.copy()
    for x0,y0,x1,y1 in P: yy=(np.arange(y0,y1)-700)%450; xx=(np.arange(x0,x1)-560)%440; F[y0:y1,x0:x1]=tile[yy][:,xx]*.8; m[y0:y1,x0:x1]=1; ground[y0:y1,x0:x1]=1
    n0=float(np.median(iz[635:695,850:915])); body=((iz>n0*.86)&(c.max(-1)<165)).astype(np.uint8); body[:,:815]=0; body[:,985:]=0; body[:560]=0; body[706:]=0; body=cv2.morphologyEx(body,cv2.MORPH_CLOSE,np.ones((15,15),np.uint8)); r=np.where(body[688:704].mean(0)>.5)[0]
    if len(r)>20:                                                    # a long dark coat below the belt, folds taken from the back
        x0,x1=r[0],r[-1]; x1=min(x1,x0+130); L=np.zeros((1080,1920),np.float32)
        for y in range(700,900): w=(y-700)/200; L[y,int(x0+4+10*w):int(x1-2-6*w)]=1
        L=cv2.GaussianBlur(L,(0,0),2.2); tx=cv2.GaussianBlur(c[600:700].min(-1),(0,0),2); tx=np.concatenate([tx[::-1]]*3,0)[:220]*.30+6; body3=np.zeros_like(F); body3[700:920]=tx[...,None]*np.array([.9,.95,1.1]); F=F*(1-L[...,None])+body3*L[...,None]; m=np.maximum(m,L*(np.arange(1080)[:,None]>699)); b=L>.5; iz[b]=n0; ground[b]=0
    m=cv2.GaussianBlur(m,(0,0),1.6)[...,None]*k; o=c*(1-m)+F*m; q=np.array(KNOB,float); u=np.interp(np.interp(t*60,np.arange(151),when()),when(slow=.083),np.arange(151)); kx,ky=np.interp(u,q[:,0],q[:,1]),np.interp(u,q[:,0],q[:,2]); x0,y0,R=int(kx)-70,int(ky)-70,140; pt=o[y0:y0+R,x0:x0+R].clip(0,255).astype(np.uint8); mm=np.zeros((R,R),np.uint8); cv2.circle(mm,(70,70),44,255,-1); fl=cv2.inpaint(pt,mm,5,cv2.INPAINT_NS).astype(np.float32); a=cv2.GaussianBlur(mm.astype(np.float32)/255,(0,0),3)[...,None]*k; o[y0:y0+R,x0:x0+R]=o[y0:y0+R,x0:x0+R]*(1-a)+fl*a; return o,iz,ground
STAY=dict(plate=((928,788,1168,842),),solid=((928,788,1168,842),(688,714,927,1006),(684,1006,1228,1068),(928,840,1168,928)),plain=((60,530,350,712),),white=((985,600,1190,715),),red=((850,770,1140,850),))
def shot(**k):
    from bloomshot import BloomShot; from unhud import Unhud
    src=when(); k={**dict(grow=.60,turn=1.24,speed=17.),**k}; F=[next(frames(SRC,1920,1080,x-.004,1,fps=60)) for x in (5.6,5.7,5.8,5.9,6.0)]; U=Unhud(F); U.solid((480,640,592,724))
    for x,y,r in((1746,800,72),(1732,583,34),(1732,456,36),(1626,452,48)): cv2.circle(U.bad,(x,y),r,1,-1)
    U.bad[495:530,1600:1652]=1; return BloomShot('projects/film02/tmp/c1/f',src,world(),(-.55,-.45,.75),hud=U,keep=((120,440,660,505),),stay=STAY,wall='projects/film02/tmp/wall/a',hz=.60,**k)
