"""The interface at the wheel (frames 0-204): picture = scene*T + C, OP = places taken as they are.  And the red-zone banner out of frames 86-167.
scene(k) -> picture without buttons and banner;  put(S,rec) -> the interface back"""
import sys,os,cv2,numpy as np; sys.path[:0]=['projects/bad05','.']
from foot import frame
from cam1 import cam,RY
P='/home/user/Newstate/projects/bad05/'; W,H=1920,1080
BT=[('e',627,313,41,49),('e',1206,382,41,49),('e',1655,467,69,76),('e',1561,594,57,68),('e',1728,632,55,71),('e',1739,578,34,41),('e',1092,508,44,46),('e',1096,597,43,51),('e',1388,655,43,51),('e',532,762,77,91),('b',366,710,442,820),('b',628,710,702,820),('e',1536,800,71,87),('e',1546,990,50,58),('e',1395,920,49,54),('e',1353,980,51,62),('e',501,980,33,40),('b',1838,112,1897,398),('b',1186,512,1242,640),('b',1258,592,1425,640),('b',1676,2,1722,48)]
BOX=[(126,6,460,62),(544,814,590,904),(1603,845,1772,1054),(1234,918,1289,1058),(616,920,672,1056),(686,920,1234,1060),(729,822,882,1050),(126,1000,690,1076),(1243,545,1318,598)]
def maps():
    p=P+'trk/huddrv.npz'
    if os.path.exists(p): z=np.load(p); return z['T'],z['C'],z['OP']
    from pm import smooth
    z=np.load(P+'trk/p0/hud0.npz'); m,sd=z['m'],z['sd']; yy,xx=np.mgrid[0:H,0:W]; hole=np.zeros((H,W),np.uint8); B=[]
    for b in BT: q=((xx-b[1])/b[3])**2+((yy-b[2])/b[4])**2<1 if b[0]=='e' else ((xx>=b[1])&(xx<b[3])&(yy>=b[2])&(yy<b[4])); hole|=q.astype(np.uint8); B.append(q)
    for x0,y0,x1,y1 in BOX+[(735,70,1185,262),(620,0,1302,86)]: hole[y0:y1,x0:x1]=1
    mr=smooth(m,hole); sr=smooth(sd,hole); T=np.ones((H,W),np.float32); C=np.zeros((H,W,3),np.float32)
    for q in B: t=sd.mean(-1)/np.maximum(sr.mean(-1),1); t=np.where(t>.93,1,np.clip(t,0,1)); T=np.where(q,t,T); C=np.where(q[...,None],np.clip(m-t[...,None]*mr,0,255)*(t[...,None]<1),C)
    OP=np.zeros((H,W),np.float32)
    for x0,y0,x1,y1 in BOX: OP[y0:y1,x0:x1]=1
    OP=np.maximum(OP,(T<.2).astype(np.float32)); T,C,OP=(a.astype(np.float32) for a in (T,C,OP)); np.savez_compressed(p,T=T,C=C,OP=OP); return T,C,OP
T,C,OP=maps(); K0=lambda f:np.array([[f,0,W/2-.5],[0,f*RY,H/2-.5],[0,0,1.]])
def unblend(f): return np.clip((f-C)/np.maximum(T,.2)[...,None],0,255)
_s={}
def source(j):
    """a picture in which the place behind the banner is seen freely: 158 left of its own banner, 210 has none"""
    if j not in _s:
        if j==158:
            f=unblend(frame(158)); from pm import patch; m=np.zeros((H,W),np.uint8)
            for cx,cy,rx,ry in ((627,313,43,51),): cv2.ellipse(m,(cx,cy),(rx,ry),0,0,360,1,-1)
            a=f[200:440,480:780].copy(); q=patch(a,m[200:440,480:780],90,60); e=cv2.GaussianBlur(m[200:440,480:780].astype(np.float32),(0,0),2)[...,None]; f[200:440,480:780]=a*(1-e)+q*e; f[:64,126:462]=f[64:68,126:462].mean(0)[None]; _s[j]=f
        else:
            from banner import src
            _s[j]=src()
    return _s[j]
GL=None
def nobanner(k,f=None):
    """(picture without the banner, how well the patch fits)"""
    f=frame(k) if f is None else f; j=158 if k<=150 else 210; s=source(j); ck,cs=cam(k),cam(j); M=K0(ck[2])@ck[1]@cs[1].T@np.linalg.inv(K0(cs[2])); w=cv2.warpPerspective(s,M,(W,H),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
    lim=760 if j==158 else 1900; v=np.zeros((H,W),np.float32); v[66 if j==158 else 92:,:lim]=1; v=cv2.warpPerspective(v,M,(W,H))
    X0,Y0,X1,Y1=(430,84,1330,330); g=lambda a:cv2.GaussianBlur(cv2.cvtColor(np.clip(a,0,255).astype(np.uint8),cv2.COLOR_BGR2GRAY),(0,0),1.5).astype(np.float32)[Y0:Y1,X0:X1]; m=np.zeros((H,W),np.uint8); m[Y0:Y1,X0:X1]=255; m[92:264,736:1186]=0; m[60:190,800:1130]=0; m[84:130,1262:1400]=0; m[236:306,1020:1120]=0
    for cx,cy,rx,ry in ((627,313,46,54),(1206,382,46,54)): cv2.ellipse(m,(cx,cy),(rx,ry),0,0,360,0,-1)
    m=(m*(v>.99)).astype(np.uint8)[Y0:Y1,X0:X1]; A=np.eye(2,3,dtype=np.float32); r=-1
    try:
        r,A=cv2.findTransformECC(g(f),g(w),A,cv2.MOTION_TRANSLATION,(3,80,1e-5),m,5); r,A=cv2.findTransformECC(g(f),g(w),A,cv2.MOTION_AFFINE,(3,120,1e-6),m,3)
    except cv2.error as e: print(k,'no fit')
    Q=np.eye(3); Q[:2]=A; T0=np.array([[1,0,X0],[0,1,Y0],[0,0,1.]]); w=cv2.warpPerspective(s,np.linalg.inv(T0@Q@np.linalg.inv(T0))@M,(W,H),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
    m=np.zeros((H,W),np.float32); m[180:258,742:1180]=1; m[86:184,800:1130]=1; ring=cv2.dilate(m,np.ones((45,45),np.uint8)); ring[:84]=0; ring*=1-cv2.dilate(m,np.ones((9,9),np.uint8)); d=f-w; b=lambda a:cv2.GaussianBlur(a,(0,0),34); low=b(np.clip(d,-25,25)*ring[...,None])/np.maximum(b(ring),1e-3)[...,None]; e=cv2.GaussianBlur(m,(0,0),5)[...,None]; o=f*(1-e)+(w+low)*e
    # the red glow that reaches up into the compass
    g2=np.zeros((90,W),np.float32); g2[20:90,840:1090]=1; g2=cv2.GaussianBlur(g2,(0,0),14,borderType=cv2.BORDER_REPLICATE)*np.clip((np.arange(90)[:,None]-20)/22,0,1); t=o[:90].copy(); gr=(t[...,0]*.5+t[...,1]*.5)*.99; red=np.maximum(t[...,2]-gr,0)*g2; t[...,2]-=red; t[...,:2]+=red[...,None]*.35; o[:90]=t; return o,r
def scene(k):
    f=frame(k); return unblend(nobanner(k,f)[0]),f
def put(S,rec,cut=None):
    m=cv2.GaussianBlur(OP,(0,0),1.)[...,None]; return (S*T[...,None]+C)*(1-m)+rec*m
if __name__=='__main__':
    O=[]
    for k in map(int,sys.argv[2:]):
        f=frame(k); n,r=nobanner(k,f); u=unblend(n); u2=np.where(OP[...,None]>.5,np.float32([60,0,90]),u); print(k,'fit %.3f'%r); O+=[cv2.resize(np.clip(a,0,255).astype(np.uint8),(960,540),interpolation=cv2.INTER_AREA) for a in (n,u2)]
    cv2.imwrite(sys.argv[1],np.vstack([np.hstack(O[i:i+2]) for i in range(0,len(O),2)]),[1,90])
