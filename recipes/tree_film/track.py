"""Camera of every frame of a kill's window from the wall and the floor: python track.py k3 ... -> tmp/pose/k3.npz (k, R, t)"""
import sys,os,cv2,numpy as np; sys.path[:0]=['projects/ny27','.']; from places import PL; from fx import Kmat,proj; from studio.video import frames
from scipy.signal import savgol_filter
def run(n):
    p=PL[n]; a,b=p['win']; r=p['ref']; a0=min(a,r); b0=max(b,r); K=Kmat(p['z']); Ki=np.linalg.inv(K); z=np.load('projects/ny27/tmp/hud.npz'); m=cv2.resize(z['fill'],(1920,1080),interpolation=cv2.INTER_NEAREST); m=cv2.dilate(m,np.ones((9,9),np.uint8)); bx=[(130,440,780,690),(560,655,1330,790),(620,0,1300,125),(130,980,1240,1080)]+([(560,380,1260,1080)] if n in('k2','k6','k7') else [(640,560,1010,1080)])+p.get('skip',[])
    for x0,y0,x1,y1 in bx: m[y0:y1,x0:x1]=255
    F=[cv2.cvtColor(f,cv2.COLOR_RGB2GRAY) for f in frames('projects/ny27/src.mp4',1920,1080,max(a0/60-.004,0),b0-a0+1,fps=60)]; free=255-m
    def lift(q,R,t):
        d=(np.c_[q,np.ones(len(q))]@Ki.T)@R; c=-R.T@t; X=np.full((len(q),3),np.nan); best=np.full(len(q),1e9)
        for kind in ('wall','floor'):
            if p[kind] is None: continue
            ax=2 if kind=='wall' else 1; s=-c[ax]/d[:,ax]; Q=c+d*s[:,None]; u,v=Q[:,0],Q[:,1] if ax==2 else Q[:,2]; bb=p.get('track',p[kind]) if kind=='wall' else p[kind]; ok=(s>.2)&(u>bb[0])&(u<bb[2])&(v>bb[1])&(v<bb[3])&(s<best)
            if kind=='wall':
                for h in p.get('holes',()): ok&=~((u>h[0])&(u<h[2])&(v>h[1])&(v<h[3]))
            X[ok]=Q[ok]; best[ok]=s[ok]
        return X
    def more(g,have,R,t):
        mk=free.copy()
        for x,y in have: cv2.circle(mk,(int(x),int(y)),14,0,-1)
        c=cv2.goodFeaturesToTrack(g,700,.004,14,mask=mk,blockSize=5)
        if c is None: return np.zeros((0,2),np.float32),np.zeros((0,3))
        c=c[:,0]; X=lift(c.astype(np.float64),R,t); ok=~np.isnan(X[:,0]); return c[ok],X[ok]
    T={r:p['pose']}; info=[]
    for step in (1,-1):
        R,t=p['pose']; q,X=more(F[r-a0],[],R,t); k=r; rv=cv2.Rodrigues(R)[0]; tv=t.reshape(3,1).copy()
        while a0<=k+step<=b0:
            if len(q)<4: q,X=more(F[k-a0],[],R,t)
            if len(q)<4: k+=step; T[k]=(R,t); info.append((k,0,0,9.)); continue
            g0,g1=F[k-a0],F[k+step-a0]; lk=dict(winSize=(31,31),maxLevel=5,criteria=(3,30,.01)); n1,st,_=cv2.calcOpticalFlowPyrLK(g0,g1,q.astype(np.float32),None,**lk); b1,s2,_=cv2.calcOpticalFlowPyrLK(g1,g0,n1,None,**lk); ok=(st[:,0]>0)&(s2[:,0]>0)&(np.abs(b1-q).max(1)<1.)&(n1[:,0]>0)&(n1[:,0]<1919)&(n1[:,1]>0)&(n1[:,1]<1079); ii=n1.round().astype(int).clip(0,[1919,1079]); ok&=free[ii[:,1],ii[:,0]]>0; q1,X1=n1[ok],X[ok]
            good=False
            if len(q1)>=8:
                s,rv2,tv2,inl=cv2.solvePnPRansac(X1.astype(np.float64),q1.astype(np.float64),K,None,rv.copy(),tv.copy(),True,300,3.,.999,flags=cv2.SOLVEPNP_ITERATIVE)
                if s and inl is not None and len(inl)>=8: inl=inl[:,0]; rv2,tv2=cv2.solvePnPRefineLM(X1[inl].astype(np.float64),q1[inl].astype(np.float64),K,None,rv2,tv2); rv,tv=rv2,tv2; q,X=q1[inl],X1[inl]; good=True
            k+=step; R=cv2.Rodrigues(rv)[0]; t=tv[:,0]; T[k]=(R,t); e=np.linalg.norm(proj(X,R,t,p['z'])[0]-q,axis=1).mean() if good else 9; info.append((k,len(q1),len(q),round(float(e),2)))
            if not good: q,X=np.zeros((0,2),np.float32),np.zeros((0,3))
            if len(q)<420: c,Y=more(F[k-a0],q,R,t); q=np.concatenate([q,c]).astype(np.float32); X=np.concatenate([X,Y])
    ks=np.array(sorted(T)); RV=np.array([cv2.Rodrigues(T[k][0])[0][:,0] for k in ks]); 
    for i in range(1,len(RV)):
        if np.linalg.norm(RV[i]-RV[i-1])>3: RV[i]*=1-2*np.pi/np.linalg.norm(RV[i])
    C=np.array([-T[k][0].T@T[k][1] for k in ks]); w=7
    if len(ks)>w: RV2=savgol_filter(RV,w,2,axis=0); C2=savgol_filter(C,w,2,axis=0)
    else: RV2,C2=RV,C
    R=np.array([cv2.Rodrigues(v)[0] for v in RV2]); t=np.array([-R[i]@C2[i] for i in range(len(ks))]); os.makedirs('projects/ny27/tmp/pose',exist_ok=True); np.savez(f'projects/ny27/tmp/pose/{n}{os.environ.get("TAG","")}.npz',k=ks,R=R,t=t); bad=[i for i in info if i[2]<25 or i[3]>1.6]; print(n,'frames',len(ks),'least points',min(i[2] for i in info),'mean error',round(float(np.mean([i[3] for i in info])),2),'weak',bad[:8],len(bad),flush=True)
    return F,a0
if __name__=='__main__':
    for n in sys.argv[1:]: run(n)
