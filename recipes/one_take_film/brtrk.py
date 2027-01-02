"""Camera of S7 after the scope goes down, F1913..1950, against the bridge's road plane (camera height = 1).  brtrk.py -> trk/br7.npz"""
import sys,cv2,numpy as np; sys.path[:0]=['projects/bad05','.']
from sheet import rd
from foot import OP
OFF=1843; A0,A1=1913+OFF,1950+OFF; K=np.array([[985,0,960],[0,1203.4,540],[0,0,1.]]); VP=np.array([932.15,305.43])
D=np.array([(VP[0]-960)/985,(VP[1]-540)/1203.4,1.]); V=np.cross(D,[1,0,0]); V/=np.linalg.norm(V)
if __name__=='__main__':
    F={k:cv2.cvtColor(f,cv2.COLOR_BGR2GRAY) for k,f in rd(A0,A1+1,1,1920,1080)}; m=np.zeros((1080,1920),np.uint8); m[335:1040]=1; m[:,:]&=(cv2.dilate((OP>.05).astype(np.uint8),np.ones((9,9),np.uint8))==0).astype(np.uint8)
    for x0,y0,x1,y1 in ((560,500,1080,1080),(0,820,760,1080),(780,740,1200,900),(800,300,1060,380),(130,420,720,520),(1300,400,1500,640),(1560,420,1700,640)): m[y0:y1,x0:x1]=0
    x=np.arange(1920)[None]; y=np.arange(1080)[:,None]; m[(y<305+(x-932)*.60+6)&(x>932)]=0; m[(y<305+(932-x)*.20+6)&(x<932)]=0        # only the road and its curb line
    cv2.imwrite('projects/bad05/tmp/brm.jpg',(F[A1]*(.35+.65*m)).astype(np.uint8),[1,85])
    p=cv2.goodFeaturesToTrack(F[A1],900,.004,9,mask=m*255); print('points',len(p)); r=np.concatenate([(p[:,0]-[960,540])/[985,1203.4],np.ones((len(p),1))],1); X=r/(r@V)[:,None]; out={}; q=p.copy(); ok=np.ones(len(p),bool); rv=np.zeros(3); tv=np.zeros(3); g=F[A1]
    for k in range(A1,A0-1,-1):
        if k<A1:
            n,st,_=cv2.calcOpticalFlowPyrLK(g,F[k],q,None,winSize=(21,21),maxLevel=4); b,st2,_=cv2.calcOpticalFlowPyrLK(F[k],g,n,None,winSize=(21,21),maxLevel=4); ok&=(st[:,0]>0)&(st2[:,0]>0)&(np.linalg.norm((b-q)[:,0],axis=1)<.6); q=n; g=F[k]
            o,rv,tv,inl=cv2.solvePnPRansac(X[ok],q[ok,0].astype(np.float64),K,None,rvec=rv.copy(),tvec=tv.copy(),useExtrinsicGuess=True,iterationsCount=300,reprojectionError=2.); inl=inl[:,0]; rv,tv=cv2.solvePnPRefineLM(X[ok][inl],q[ok,0][inl].astype(np.float64),K,None,rv,tv); e=cv2.projectPoints(X[ok][inl],rv,tv,K,None)[0][:,0]-q[ok,0][inl]; n_=len(inl); er=np.sqrt((e**2).sum(1)).mean()
        else: n_,er=len(p),0
        R=cv2.Rodrigues(rv)[0]; C=-R.T@tv.ravel(); out[k-OFF]=np.r_[rv.ravel(),tv.ravel()]; print(k-OFF,'pts',ok.sum(),n_,'err %.2f'%er,'rot deg',np.degrees(rv.ravel()).round(2),'C',C.round(3))
    np.savez('projects/bad05/trk/br7.npz',F=np.array(list(out)),p=np.array(list(out.values())))
