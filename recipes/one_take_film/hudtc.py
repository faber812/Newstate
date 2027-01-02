"""What my driving buttons do to the picture: picture = scene*T + C, from how much every pixel moves over time.  -> trk/p0/hud0.npz (frames 0-204), hud1.npz (208-230)"""
import sys,cv2,numpy as np; sys.path[:0]=['projects/bad05','.']
from sheet import rd
def est(frames,boxes,name):
    n=0;m=np.zeros((1080,1920,3));q=m.copy()
    for a,b,s in frames:
        for i,f in rd(a,b,s,1920,1080): g=f.astype(np.float64); m+=g; q+=g*g; n+=1
    m/=n; sd=np.sqrt(np.maximum(q/n-m*m,0)); T=np.ones((1080,1920),np.float32); C=np.zeros((1080,1920,3),np.float32)
    for x0,y0,x1,y1 in boxes:
        p=14; L=slice(max(x0-p,0),max(x0-2,1)); R=slice(x1+2,min(x1+p,1920)); k=np.ones((31,1))/31; w=np.linspace(0,1,x1-x0)[None,:,None]
        ref=lambda a:(lambda l,r:l[:,None]*(1-w)+r[:,None]*w)(*[cv2.blur(a[y0:y1,c].mean(1)[:,None].astype(np.float32),(1,41))[:,0] for c in (L,R)])
        sr,mr=ref(sd),ref(m); t=(sd[y0:y1,x0:x1].mean(-1)/np.maximum(sr.mean(-1),1)).astype(np.float32); t=np.clip(cv2.medianBlur(t,3),0,1); t=np.where(t>.90,1,t); T[y0:y1,x0:x1]=t; C[y0:y1,x0:x1]=np.clip(m[y0:y1,x0:x1]-t[...,None]*mr,0,255)*(t<1)[...,None]
    np.savez_compressed(f'projects/bad05/trk/p0/{name}.npz',T=T,C=C.astype(np.float32),sd=sd.astype(np.float32),m=m.astype(np.float32)); print(name,n); return T,C
B0=[(700,70,1220,275),(570,262,680,368),(1150,325,1262,436),(1040,478,1130,530),(1050,540,1140,645),(1182,505,1400,668),(1385,595,1440,672),(1585,392,1725,535),(1500,535,1605,655),(1668,545,1785,700)]
B1=[(1150,325,1262,436),(1040,478,1130,530),(1050,540,1140,645),(1182,505,1400,640),(1395,400,1480,495),(1580,395,1685,530),(1525,490,1620,600),(1695,530,1785,635)]
if __name__=='__main__':
    T,C=est([(0,204,3)],B0,'hud0'); T1,C1=est([(208,230,1),(238,262,1),(418,446,1),(486,526,1),(560,614,2)],B1,'hud1')
    o=np.hstack([np.dstack([T*255]*3),np.clip(C,0,255)])[250:720]; o1=np.hstack([np.dstack([T1*255]*3),np.clip(C1,0,255)])[250:720]; cv2.imwrite('projects/bad05/tmp/tc.jpg',cv2.resize(np.vstack([o,o1]).astype(np.uint8),None,fx=.5,fy=.5,interpolation=cv2.INTER_AREA),[1,90])
