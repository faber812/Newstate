"""Distances in metres of other frames of the place (solved pose + network's map tied to points and street).  st_metric.py k k ... -> cl/st_m<k>.npz (inv 540x960, rms)"""
import sys,cv2,numpy as np; sys.path[:0]=['projects/edit04','.']
from place import Place,RY
from wallgeo import live4k
from zone import dz
import dep
W,H=1920,1080; ZS=-8.05; P=Place('s2')
def rays(R,F,w=W,h=H): u,t=np.meshgrid(((np.arange(w)+.5)*W/w-.5-W/2)/F,((np.arange(h)+.5)*H/h-.5-H/2)/(F*RY)); return np.stack([u,t,np.ones_like(u)],-1)@R
def metric(k):
    C,R,F=P.cam(k); R=np.asarray(R); I=dz(cv2.resize(live4k(k),(W,H),interpolation=cv2.INTER_AREA)); d,_=dep.fine(I[...,::-1],630,(2,3),4); d=cv2.medianBlur(cv2.resize(d.astype(np.float32),(W,H),interpolation=cv2.INTER_CUBIC),5); D=rays(R,F); vg=np.where(D[...,2]<-1e-3,D[...,2]/(ZS-C[2]),0)
    i=int(np.argmin(np.abs(P.k-k))); ids=np.unique(np.concatenate([P.vis[j] for j in range(max(0,i-4),min(len(P.k),i+5))])); p=P.proj(P.P[ids],k); ok=(p[:,2]>1)&(p[:,0]>6)&(p[:,0]<W-6)&(p[:,1]>6)&(p[:,1]<H-6); p=p[ok]; x=d[p[:,1].astype(int),p[:,0].astype(int)]; y=1/p[:,2]; w=np.ones(len(x))
    for _ in range(40): A=np.stack([x,np.ones_like(x)],1); c=np.linalg.lstsq(A*w[:,None],y*w,rcond=None)[0]; r=y-A@c; s=1.48*np.median(np.abs(r))+1e-6; w=1/(1+(r/(2*s))**2)
    v=c[0]*d+c[1]
    for it in range(2):
        M=(vg>.006)&(np.abs(v-vg)<(.10 if it==0 else .06)*vg+.0015); num=cv2.resize(((vg-v)*M).astype(np.float32),(W//4,H//4),interpolation=cv2.INTER_AREA)*.1; den=cv2.resize(M.astype(np.float32),(W//4,H//4),interpolation=cv2.INTER_AREA)*.1; r=y-v[p[:,1].astype(int),p[:,0].astype(int)]
        for (a,b,_),e in zip(p,r):
            if abs(e)<.012: num[int(b)//4,int(a)//4]+=e; den[int(b)//4,int(a)//4]+=1
        v=np.maximum(v+cv2.resize(cv2.GaussianBlur(num,(0,0),26)/(cv2.GaussianBlur(den,(0,0),26)+2e-4),(W,H),interpolation=cv2.INTER_CUBIC),.004)
    e=v[p[:,1].astype(int),p[:,0].astype(int)]/y; np.savez('projects/edit04/cl/st_m%d.npz'%k,inv=cv2.resize(v,(960,540),interpolation=cv2.INTER_NEAREST).astype(np.float32),C=C,R=R,F=F); print(k,'points',len(p),'ratio',np.percentile(e,[10,50,90]).round(2),'street share %.2f'%M.mean(),'camera',(np.asarray(C)-[0,0,ZS]).round(2),'f %.0f yaw %.1f pitch %.1f'%(F,np.degrees(np.arctan2(R[2,0],R[2,1])),np.degrees(np.arcsin(R[2,2]))),flush=True)
    Z=C[2]+D[...,2]/v-ZS; o=cv2.applyColorMap((np.clip(Z/8,0,1)*255).astype(np.uint8),cv2.COLORMAP_TURBO); cv2.imwrite('projects/edit04/tmp/m%d.jpg'%k,cv2.resize(np.hstack([I,o]),(1280,360),interpolation=cv2.INTER_AREA),[1,86])
if __name__=='__main__': [metric(int(k)) for k in sys.argv[1:]]
