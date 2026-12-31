"""The signature: the bullet's golden trail over the whole island writes the nick. python sign.py out.png [scale]"""
import sys,os,cv2,math,time,numpy as np; sys.path[:0]=['projects/film02','.']; from studio.world import World,camera,words
from scipy.interpolate import splprep,splev
S='projects/<name>/lab/'; sc=float(sys.argv[2]) if len(sys.argv)>2 else 1.; W,H=int(1920*sc)//4*4,int(1080*sc)//4*4
CAM=dict(x=0.,y=-7350.,alt=5200.,pitch=-37.5,yaw=0.,fov=56.)
# the nick as one pen line, laid level over the island: a picture of WIDx... metres
from PIL import Image,ImageDraw,ImageFont
CX,CY,WID=80.,420.,6900.; ZT=420.; NICK=os.environ.get('NICK','')
def ribbon():
    f=ImageFont.truetype('projects/ideas03/tmp/fonts/Sacramento-Regular.ttf',900); im=Image.new('L',(4600,1500)); x=120
    for i,ch in enumerate(NICK):
        a=Image.new('L',im.size); ImageDraw.Draw(a).text((x-f.getbbox(ch)[0],160),ch,255,font=f); b=a.getbbox(); im=Image.fromarray(np.maximum(np.array(im),np.array(a))); x=b[2]+(75,-70,-95,15,0)[min(i,4)]
    b=im.getbbox(); a=np.array(im.crop((b[0]-60,b[1]-60,b[2]+60,b[3]+60))); return a
R=ribbon(); MP=WID/(R.shape[1]-120)
TALL=2.25
def proj(P,z):
    c=camera(CAM,W).astype(np.float64); v=np.concatenate([P,np.full((len(P),1),z)],1)-c[:3]; d=v@c[3:6]; return np.stack([v@c[6:9]/d/c[12]+W/2,H/2-v@c[9:12]/d/c[12]],1),d
def ground(w):
    """world x,y of every pixel (sea level is close enough from this height, two steps for the hills)"""
    c=camera(CAM,W).astype(np.float64); x,y=np.meshgrid(np.arange(W)+.5-W/2,-(np.arange(H)+.5-H/2)); d=c[3:6]+x[...,None]*c[12]*c[6:9]+y[...,None]*c[12]*c[9:12]; z=0.; n=w.h.shape[0]
    for _ in range(4): t=(z-c[2])/d[...,2]; X=c[0]+d[...,0]*t; Y=c[1]+d[...,1]*t; z=np.maximum(cv2.remap(w.h,((X+w.half)/(2*w.half)*n).astype(np.float32),((w.half-Y)/(2*w.half)*n).astype(np.float32),cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,borderValue=0),0)
    return X.astype(np.float32),Y.astype(np.float32)
if __name__=='__main__':
    t0=time.time(); w=World(S+'world_gold'); puffs=[[-4300,2700,900,2.2],[4700,2300,1000,2.4],[-4700,-2300,800,2.2],[4600,-2600,800,2.0],[-1200,4300,1000,2.2],[2300,4500,900,2.0]]
    im=w.frame([dict(CAM,x=CAM['x']+j*.0) for j in range(3)],W,H,clouds=-.6,haze=1.5e-5,seed=3,exposure=1.02,puffs=puffs); L=(im.astype(np.float32)/255)**2.2; print('island %.1fs'%(time.time()-t0),flush=True)
    X,Y=ground(w); h_,w_=R.shape; hw,hh=w_*MP/2,h_*MP*TALL/2
    PD=1600; d=cv2.distanceTransform(cv2.copyMakeBorder((R<128).astype(np.uint8),PD,PD,PD,PD,cv2.BORDER_CONSTANT,value=1),cv2.DIST_L2,5)*MP; D=cv2.remap(d,((X-CX+hw)/MP+PD).astype(np.float32),((CY+hh-Y)/MP/TALL+PD).astype(np.float32),cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,borderValue=9000); gl=(ZT**2/(D**2+ZT**2))**1.5; gl=cv2.GaussianBlur(gl,(0,0),6*sc)
    L=L*(.60*np.float32([.92,.97,1.10])); L=L*(1+2.3*gl[...,None]*np.float32([1.,.66,.26]))+gl[...,None]*np.float32([.036,.020,.006])
    # the trail itself: a hot thin core inside a soft ribbon
    q=2; inn=cv2.distanceTransform((R>127).astype(np.uint8),cv2.DIST_L2,5); core=np.clip(inn/max(inn.max(),1)*2.0-.55,0,1).astype(np.float32); soft=(R/255.).astype(np.float32); P4=np.array([[CX-hw,CY+hh],[CX+hw,CY+hh],[CX+hw,CY-hh],[CX-hw,CY-hh]]); p,_=proj(P4,ZT); M=cv2.getPerspectiveTransform(np.float32([[0,0],[w_,0],[w_,h_],[0,h_]]),np.float32(p*q)); wp=lambda a:cv2.resize(cv2.warpPerspective(cv2.GaussianBlur(a,(0,0),2.5),M,(W*q,H*q),flags=cv2.INTER_AREA),(W,H),interpolation=cv2.INTER_AREA); T=wp(core); T2=wp(soft)
    halo=sum(cv2.GaussianBlur(T,(0,0),s*sc)*k for s,k in ((4,.50),(12,.55),(36,.70),(90,.60)))
    L=L*(1-.55*np.clip(T2,0,1))[...,None]+T2[...,None]*np.float32([1.05,.62,.16])*.75+T[...,None]*np.float32([2.6,2.0,1.05])+halo[...,None]*np.float32([1.0,.56,.16])*.75
    # the kills: thirteen bright points on the line
    sk=np.stack(np.nonzero(inn>.5*inn.max()),1); o=np.argsort(sk[:,1]); sk=sk[o]; rk=np.random.default_rng(6); ks=[]
    for v in np.linspace(sk[0,1]+60,sk[-1,1]-90,13): q_=sk[np.abs(sk[:,1]-v)<6]; ks.append(q_[rk.integers(len(q_))]); P=np.zeros((H,W),np.float32)
    for r_,c_ in ks: p,_=proj(np.array([[CX-hw+c_*MP,CY+hh-r_*MP*TALL]]),ZT); cv2.circle(P,tuple(int(v*16) for v in p[0]),int(3.0*sc*16),1.,-1,cv2.LINE_AA,4)
    r_,c_=sk[-1]; p,_=proj(np.array([[CX-hw+c_*MP,CY+hh-r_*MP*TALL]]),ZT); cv2.circle(P,tuple(int(v*16) for v in p[0]),int(7*sc*16),1.6,-1,cv2.LINE_AA,4); star=P*1.6+sum(cv2.GaussianBlur(P,(0,0),s*sc)*k for s,k in ((4,2.2),(11,3.4),(26,4.5))); L=L+star[...,None]*np.float32([1.15,.93,.62])
    L=L*(2.51*L*1.25+.03)/(L*1.12*(2.43*L*1.12+.59)+.14) if False else 1-np.exp(-L*1.55); g=L.mean(-1,keepdims=True); L=np.clip(g+(L-g)*1.12,0,1)**(1/2.2)
    r=np.random.default_rng(1); cv2.imwrite(sys.argv[1],np.clip(L[...,::-1]*255+r.normal(0,1.1,(H,W,1)),0,255).astype(np.uint8)); print('done %.1fs'%(time.time()-t0))
