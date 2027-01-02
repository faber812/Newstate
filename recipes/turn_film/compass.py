"""Absolute direction of the camera read from the compass strip.  python compass.py -> cl/yaw.npy (degrees, one per frame of the recording, nan = not read)"""
import sys,cv2,numpy as np; sys.path[:0]=['projects/edit04','.']
from sheet import rd
from multiprocessing import Pool
K=147.3/45; N=int(round(360*K)); A={1665:327.2,1700:349.3,1716:80.8,1740:173.9,1850:143.3,1908:134.4,1930:139.6}
def strip(f):
    g=cv2.cvtColor(f[46:80,560+74:560+722],cv2.COLOR_BGR2GRAY).astype(np.float32); return np.clip(g-cv2.morphologyEx(cv2.GaussianBlur(g,(0,0),.7),cv2.MORPH_OPEN,np.ones((9,9),np.uint8)),0,70)
def part(ab): return [(i,strip(f)) for i,f in rd(ab[0],ab[1],1)]
if __name__=='__main__':
    R=[(1530,1785),(1785,2040),(2040,2300),(2300,2560),(2660,2920),(3100,3376),(3376,3640),(3640,3900),(3900,4100),(4100,4300),(4300,4514),(840,1100),(1400,1530),(452,820)]
    with Pool(4) as p: S=dict(sum(p.map(part,R,chunksize=1),[]))
    X=np.arange(648)-(400-74); ref=np.zeros((34,N),np.float32); cnt=np.zeros(N,np.float32)
    for k,y in A.items():
        j=np.round(y*K+X).astype(int)%N; w=np.clip(1-np.abs(X)/300.,0.02,1)**2; np.add.at(ref.T,j,(S[k]*w).T); np.add.at(cnt,j,w)
    ref/=np.maximum(cnt,1e-3); Y=np.full(4514,np.nan); Q=np.zeros(4514)
    for it in range(2):
        rf=np.fft.rfft(ref-ref.mean(),axis=1); n2=None
        for k,s in S.items():
            b=np.zeros((34,N),np.float32); t=s-s.mean(); b[:,:648]=t; c=np.fft.irfft((rf*np.conj(np.fft.rfft(b,axis=1))).sum(0),n=N); m=int(c.argmax()); a,o,d=c[m-1],c[m],c[(m+1)%N]; m=m+.5*(a-d)/(a-2*o+d+1e-9); Y[k]=((m+(400-74))/K)%360; Q[k]=o/(np.linalg.norm(t)*np.linalg.norm(ref)+1e-6)
        if it==0:
            ref[:]=0; cnt[:]=0
            for k,s in S.items():
                if Q[k]<.25: continue
                j=np.round(Y[k]*K+X).astype(int)%N; np.add.at(ref.T,j,s.T); np.add.at(cnt,j,1)
            ref/=np.maximum(cnt,1)
    Y[Q<.2]=np.nan; np.save('projects/edit04/cl/yaw.npy',Y); cv2.imwrite('projects/edit04/tmp/compref.png',np.clip(ref*3,0,255).astype(np.uint8))
    print('read',np.isfinite(Y).sum(),'of',len(S),'check',{k:(v,round(float(Y[k]),1)) for k,v in A.items()},'lowest quality',round(float(Q[list(S)].min()),2))
    for nm,a,b in (('S4',1530,2038),('S6',3140,3345),('S8',4100,4512)):
        o=np.load(f'projects/edit04/cl/rot_{a}.npz')['o']; k=o[:,0].astype(int); dy=(Y[k+1]-Y[k]+180)%360-180; f=np.degrees(o[:,1]); ok=(np.abs(dy)>.6)&(o[:,4]>40)&np.isfinite(dy); print(nm,'moving frames',ok.sum(),'real focal',[(int(x),int(990*u/v)) for x,u,v in zip(k[ok][::max(1,ok.sum()//26)],f[ok][::max(1,ok.sum()//26)],dy[ok][::max(1,ok.sum()//26)])])
