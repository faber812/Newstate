"""The clean closing view: no interface, no zone, no player; seen from the camera of one frame, put together from all frames of the last walk.
python hill.py ref out  -> cl/hill.npz (im 3840x2160 BGR, inv 960x540 inverse distance, sure), tmp/hill.jpg"""
import sys,os,cv2,numpy as np; sys.path[:0]=['projects/edit04','.']
from donor import Scene
from zone import dz,veil,EDGE,V
W,H=1920,1080
Z=np.load('projects/edit04/cl/tc_plain.npz'); T=Z['T'].astype(np.float32); C=Z['C'].astype(np.float32)
BOX=[(40,440,640,640),(716,800,892,1045),(120,980,1340,1080),(440,0,1380,140),(900,395,1020,505),(155,645,255,765),(1385,405,1475,500),(1580,395,1690,525),(1690,530,1790,625),(1720,950,1920,1080),(880,440,1040,640),(460,930,540,1030),(920,825,1180,925),(1160,915,1500,1070),(1130,90,1300,135),(500,770,620,900),(1820,690,1920,740),(1830,100,1910,420),(1660,0,1730,60)]
def bad(k):
    m=((T<.55)|(np.abs(cv2.Laplacian(cv2.GaussianBlur(T,(0,0),1.2),cv2.CV_32F))>.05)).astype(np.uint8)
    for x0,y0,x1,y1 in BOX: m[y0:y1,x0:x1]=1
    m[600:,480:985]=1                      # the player
    if k>=4376: m[640:752,690:1232]=1; m[430:700,350:500]=1
    m[100:900,0:370]|=(0)
    return cv2.dilate(m,np.ones((9,9),np.uint8))
def frame(k):
    """4K frame without see-through buttons and without the veil"""
    f=cv2.imread(f'projects/edit04/k4/{k:05d}.jpg'); f=cv2.resize(f,(3840,2160),interpolation=cv2.INTER_CUBIC); s=cv2.resize(f,(W,H),interpolation=cv2.INTER_AREA); w1=np.clip((s.astype(np.float32)-C)/np.maximum(T,.3)[...,None],0,255).astype(np.uint8); a=veil(w1)
    T4=cv2.resize(np.maximum(T,.3),(3840,2160),interpolation=cv2.INTER_LINEAR)[...,None]; C4=cv2.resize(C,(3840,2160),interpolation=cv2.INTER_LINEAR); w=(f.astype(np.float32)-C4)/T4; A=cv2.resize(a,(3840,2160),interpolation=cv2.INTER_CUBIC)[...,None]; o=(w-A*V)/(1-A); return np.clip(o,0,255).astype(np.uint8),cv2.resize(a,(W,H),interpolation=cv2.INTER_LINEAR)
def spots(f):
    """drops of blood on the glass"""
    g=cv2.GaussianBlur(cv2.resize(f,(W,H),interpolation=cv2.INTER_AREA),(0,0),2).astype(np.float32); m=((g[...,2]>1.10*g[...,1]+6)&(g[...,2]>g[...,0]*.80)&(g[...,1]<175)).astype(np.uint8); m[:,420:1470]=0; m[900:]=0; m=cv2.morphologyEx(m,cv2.MORPH_OPEN,np.ones((5,5),np.uint8)); return cv2.dilate(m,np.ones((31,31),np.uint8))
def clean_depth(inv):
    """the distances without buttons, without the player, the sky far away"""
    a=cv2.resize(inv,(1280,720),interpolation=cv2.INTER_AREA).copy(); ns=a>.013; tw=np.zeros_like(ns); tw[0:55,668:704]=1; top=np.zeros_like(ns); top[:55]=1; ns[top&~tw]=0; ns[:90,722:870]=0; ns[:342,1040:]=0; ns[:118,:640]=0
    hut=np.zeros_like(ns); hut[300:412,70:352]=1; hut[412:472,88:346]=1; a[hut&(a>.02)]=1/16.6; a[300:472,352:372]=np.where(a[300:472,352:372]>.02,a[300:472,352:372],a[300:472,352:372])
    for y in range(418,720):
        x0,x1=(440,668) if y<500 else (300,676); l=np.median(a[y,x0-14:x0]); r=np.median(a[y,x1:x1+14]); a[y,x0:x1]=np.linspace(l,r,x1-x0)
    a[~ns]=0; b=cv2.GaussianBlur(a,(0,0),2.); a[470:]=b[470:]; return cv2.resize(a,(W,H),interpolation=cv2.INTER_LINEAR),cv2.resize((~ns).astype(np.uint8),(W,H),interpolation=cv2.INTER_NEAREST)
if __name__=='__main__':
    K=int(sys.argv[1]); S=Scene('s8'); D=[k for k in S.zk if 4166<=k<=4512 and os.path.exists(f'projects/edit04/k4/{k:05d}.jpg')]; inv,sky=clean_depth(S.z(K)); inv=np.maximum(inv,1e-4); n=len(D); im=np.zeros((n,2160,3840,3),np.uint8); wt=np.zeros((n,H,W),np.float32)
    for i,k in enumerate(D):
        f,a=frame(k); B=np.maximum(bad(k),spots(f)); u,v,zz=S.to(K,k,inv) if k!=K else (*np.meshgrid(np.arange(W,dtype=np.float32),np.arange(H,dtype=np.float32)),1/inv); b=cv2.remap(B.astype(np.float32),u,v,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,borderValue=1); va=cv2.remap(a,u,v,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE); ok=(u>=1)&(u<=W-2)&(v>=1)&(v<=H-2)&(zz>0); q=1/np.maximum(zz,1e-3); qs=cv2.remap(S.z(k),u,v,cv2.INTER_LINEAR); hid=(qs>q*1.35+.01)&(sky<1)
        u4=cv2.resize(u,(3840,2160),interpolation=cv2.INTER_LINEAR)*2+.5; v4=cv2.resize(v,(3840,2160),interpolation=cv2.INTER_LINEAR)*2+.5; im[i]=cv2.remap(f,u4,v4,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE); near=np.exp(-abs(k-K)/110.)*(1 if k>4300 else .05); wt[i]=ok*(b<.02)*np.clip(1-va*1.6,.03,1)*(1-.9*hid)*near; print(k,'%.2f'%(wt[i]>.02).mean(),end=' ',flush=True)
    out=np.zeros((2160,3840,3),np.uint8); tot=wt.sum(0); 
    for y in range(0,2160,120):
        w=np.stack([cv2.resize(wt[i,y//2:y//2+60],(3840,120),interpolation=cv2.INTER_LINEAR) for i in range(n)]); x=im[:,y:y+120]
        for c in range(3): o=np.argsort(x[...,c],0,kind='stable'); xs=np.take_along_axis(x[...,c],o,0); ws=np.cumsum(np.take_along_axis(w,o,0),0); j=(ws>=ws[-1:]*.5).argmax(0); out[y:y+120,...,c]=np.take_along_axis(xs,j[None],0)[0]
    np.savez('projects/edit04/cl/hill.npz',im=out,inv=inv.astype(np.float32),tot=tot.astype(np.float16),sky=sky,own=im[D.index(K)],ownw=wt[D.index(K)].astype(np.float16)); v=cv2.resize(out,(1920,1080),interpolation=cv2.INTER_AREA); v2=v.copy(); v2[tot<.02]=(255,0,255); cv2.imwrite('projects/edit04/tmp/hill.jpg',np.vstack([v,v2]),[1,90]); print('\nholes %.3f'%(tot<.02).mean())
