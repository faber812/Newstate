"""Camera of the recording's frames 0-230 in the world of scam.py (the field of the first drive).  cam(k) -> C, R, f"""
import sys,numpy as np; sys.path[:0]=['projects/bad05','.']
from duel import Duel
import scam
_W1=Duel('p1'); RY=scam.RY
def _fit():
    K=[k for k in range(168,231,2)]; a=[_W1.cam('a',k) for k in K]; b=[scam.cam(k) for k in K]; A=np.array([q[0] for q in a]); B=np.array([q[0] for q in b])
    # rotation from the turns of the cameras, scale and place from their paths
    M=sum(q[1].T@p[1] for p,q in zip(a,b)); U,_,V=np.linalg.svd(M); R=U@np.diag([1,1,np.linalg.det(U@V)])@V; A_=A@R.T; a0,b0=A_.mean(0),B.mean(0); s=((A_-a0)*(B-b0)).sum()/((A_-a0)**2).sum(); t=b0-s*a0; e=np.linalg.norm(s*A_+t-B,axis=1); ang=[np.degrees(np.arccos(np.clip((np.trace(q[1]@R@p[1].T)-1)/2,-1,1))) for p,q in zip(a,b)]; return R,s,t,e,ang,[q[2] for q in a]
Rf,sf,tf,_e,_ang,_f=_fit()
def cam(k):
    if k>=168: return scam.cam(k)
    C,R,f=_W1.cam('a',k); return sf*(Rf@C)+tf,R@Rf.T,f
def proj(X,k): C,R,f=cam(k); q=(np.atleast_2d(X)-C)@R.T; return np.stack([960+f*q[:,0]/q[:,2],540+f*RY*q[:,1]/q[:,2],q[:,2]],1)
if __name__=='__main__':
    print('fit: way %.3f, off %.3f max %.3f units, turn %.2f max %.2f deg, f %.0f / %.0f'%(sf,_e.mean(),_e.max(),np.mean(_ang),np.max(_ang),np.mean(_f),scam.cam(200)[2]))
    X=np.array([[-1.25+s*4.75/2,4.2,z] for s in (-1,1) for z in (-.345,.675)])
    for k in list(range(0,168,12))+[160,164,167,168,170]: p=proj(X,k); C=cam(k)[0]; print(k,'camera',C.round(2),'left x %d right x %d  top %d..%d  foot %d..%d  depth %.1f'%(p[0,0],p[2,0],p[1,1],p[3,1],p[0,1],p[2,1],p[:,2].min()))
