"""Kill seven: the game laid the caption of another player's kill over ours for 70 frames. The other text goes, ours (taken from the moment it stands alone) stays readable."""
import sys; sys.path[:0]=['projects/ny27/at']; from base import *
X0,X1=556,1364; Y0,Y1=678,726; T_='projects/ny27/at/t/cap7.npz'
def hat(g,n=13): return cv2.subtract(g,cv2.morphologyEx(g,cv2.MORPH_OPEN,np.ones((n,n),np.uint8)))
def make():
    A=[];C=[];B=[]
    for f in rd(2533,2549): r=f[Y0:Y1,X0:X1]; g=r.min(-1); t=hat(g).astype(np.float32); A.append(np.clip(t/(np.maximum(236.-(g-t),60)),0,1)); C.append(r)
    for f in rd(2446,2461): B.append(hat(f[Y0:Y1,X0:X1].max(-1)))
    a=np.min(A,0); m=a>.75; col=np.median(np.array(C)[:,m].reshape(-1,3),0); a=np.where(cv2.dilate((a>.35).astype(np.uint8),np.ones((3,3),np.uint8))>0,np.clip(a*1.12,0,1),0); g=(np.min(B,0)>16).astype(np.uint8)
    dy={}
    for k,f in zip(range(2520,2533),rd(2520,2533)):
        h=hat(f[Y0:Y1+60,X0:X1].max(-1)).astype(np.float32); G_=g.astype(np.float32); G_[:,130:680]=0; s=[]
        for d in range(0,58): q=np.zeros_like(h); q[d:d+Y1-Y0]=G_; s.append(float((h*q).sum()/q.sum()-(h*(1-q))[:,np.r_[0:130,680:X1-X0]].mean()))
        i=int(np.argmax(s)); dy[k]=(i,round(s[i],1))
    print('other text slides',dy); print('letters',int(m.sum()),'colour',col); np.savez(T_,a=a.astype(np.float32),c=np.float32(col),g=g)
SL={2525:0,2526:0,2527:12,2528:23,2529:33,2530:43}
_z=None
def fix(f,k):
    """frame k of the recording with one caption"""
    global _z
    if not 2464<=k<=2531: return f
    if _z is None: z=np.load(T_); _z=(z['a'],z['c'],z['g'])
    a,c,g=_z; f=f.copy(); go=float(ss(k,2463,2471)); my=float(ss(k,2467,2476)); d=SL.get(k,0 if k<2527 else None); r=f[Y0:Y1+60,X0:X1].copy(); m=np.zeros(r.shape[:2],np.uint8)
    if d is not None: m[d:d+Y1-Y0]=cv2.dilate(g,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(7,7 if k<2525 else 15)))
    m[:Y1-Y0]|=cv2.dilate((a>.05).astype(np.uint8),np.ones((5,5),np.uint8)); big=cv2.dilate((cv2.morphologyEx(r.max(-1),cv2.MORPH_OPEN,np.ones((21,21),np.uint8))>150).astype(np.uint8),np.ones((9,9),np.uint8)); m[big>0]=0
    q=cv2.inpaint(r,m,4,cv2.INPAINT_TELEA); s=cv2.GaussianBlur(q,(0,0),1.6); w=cv2.GaussianBlur(m.astype(np.float32),(0,0),1.)[...,None]; q=q*(1-w)+s*w; o=r*(1-go)+q*go; e=np.zeros(r.shape[:2],np.float32); e[:Y1-Y0]=a*my; o=o*(1-e[...,None])+c*e[...,None]; f[Y0:Y1+60,X0:X1]=np.clip(o+.5,0,255).astype(np.uint8); return f
if __name__=='__main__':
    make(); O=[]; F={2456+i:f.copy() for i,f in enumerate(rd(2456,2536))}
    for k in (2466,2469,2472,2476,2479,2490,2505,2525,2526,2527,2528,2529,2530,2532): x=F[k][650:800,540:1380]; b=fix(F[k],k)[650:800,540:1380]; r=np.hstack([x,b]).copy(); cv2.putText(r,str(k),(6,22),0,.7,(255,255,0),2); O.append(r)
    cv2.imwrite('projects/ny27/at/t/cap7.jpg',np.vstack(O)[:,:,::-1],[1,90])
