"""One steady distance scale for the depth pictures after every kill, so the light front moves evenly: t/steady.npz {kill: [source frame, scale]} and the enemy's own depth.
The depth of single pictures has a free scale; neighbouring pictures are compared pixel by pixel after the camera's shift."""
import os
import sys; sys.path[:0]=['projects/ny27/at']
import at; from at import *
O={}
def load(k):
    f=f'projects/ny27/tmp/deep/{k:05d}.npy'
    return cv2.GaussianBlur(np.load(f).astype(np.float32),(0,0),2.) if os.path.exists(f) else None
HU=cv2.resize(HUDM,(960,540),interpolation=cv2.INTER_AREA)>.2; HU[290:,330:560]=1      # the interface and the player himself
for kn in KILL:
    a=KSRC[kn]; ks=[k for k in range(a,a+44) if load(k) is not None]; s=1.; S_=[(ks[0],1.)]; prev=load(ks[0]); r=[]
    x,y=KPOS[kn]; d=prev; m0=float(d.max())
    for k0,k in zip(ks,ks[1:]):
        d=load(k); dx,dy=(CX[k]-CX[k0])/2,(CY[k]-CY[k0])/2; w=cv2.warpAffine(d,np.float32([[1,0,-dx],[0,1,-dy]]),(960,540),borderValue=-1) if abs(dx)<400 and abs(dy)<250 else d; ok=(w>.03*d.max())&(prev>.03*prev.max())&~HU
        q=float(np.median(w[ok]/prev[ok])) if ok.sum()>4000 else 1.; q=q if .5<q<2 else 1.; s*=q; S_.append((k,s)); prev=d
    E_=[]
    for k,v in S_[:9]:
        d=load(k); xx=min(max(x+CX[k]-CX[a],40),W-41); yy=min(max(y+CY[k]-CY[a],40),H-41); E_.append(float(np.median(d[int(yy/2)-4:int(yy/2)+5,int(xx/2)-4:int(xx/2)+5]))/v)
    O[kn]=np.float32(S_); O[kn+'e']=np.float32([np.median(E_),m0]); print(kn,'enemy %.3f of the nearest'%(np.median(E_)/m0),'scale',' '.join('%.2f'%v for _,v in S_[::3]))
np.savez('projects/ny27/at/t/steady.npz',**O)
