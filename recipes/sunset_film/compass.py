"""Heading of the camera from the game's own compass strip for the whole recording -> t/compass.npz (k, h degrees, s score)"""
import sys; sys.path[:0]=['projects/ny27/at']; from base import *; from multiprocessing import Pool
X0,X1,Y0,Y1=655,1325,38,72; PPD=49./15.; S0=4; NX=(X1-X0)*S0; WT=int(360*PPD*S0)
KNOWN={378:358.,440:55.6,455:67.05,466:83.9,482:77.,500:78.2,522:70.9,532:51.4,560:34.,600:14.7,640:51.4,655:70.2,670:85.4,690:91.,700:92.6,714:94.1,750:94.1,794:98.,824:98.9}
def strips(r):
    O=[]
    for k,f in zip(range(*r),rd(*r)): g=cv2.cvtColor(f[Y0:Y1,X0:X1],cv2.COLOR_RGB2GRAY).astype(np.float32); t=g-cv2.morphologyEx(g,cv2.MORPH_OPEN,np.ones((1,13),np.uint8)); O.append((k,np.clip(t-10,0,70)))
    return O
def acc(items):
    A=np.zeros((Y1-Y0,WT),np.float32); N=np.zeros(WT,np.float32)+1e-3; xs=np.arange(NX)
    for h,t in items: b=cv2.resize(t,(NX,Y1-Y0),interpolation=cv2.INTER_LINEAR); j=np.round(h*PPD*S0+(xs-NX/2)).astype(int)%WT; ok=(xs>60)&(xs<NX-60); np.add.at(A.T,j[ok],b.T[ok]); np.add.at(N,j[ok],1.)
    return A/N
def find(a):
    T,L=a; O=[]
    for k,t in L:
        b=cv2.resize(t,(NX,Y1-Y0),interpolation=cv2.INTER_LINEAR)[:,60:-60]; TT=np.hstack([T,T[:,:b.shape[1]]]); r=cv2.matchTemplate(TT,b,cv2.TM_CCOEFF_NORMED)[0][:WT]; i=int(r.argmax()); p,q,s=r[(i-1)%WT],r[i],r[(i+1)%WT]; u=.5*(p-s)/(p-2*q+s+1e-9); u=0 if abs(u)>1 else u; O.append((k,((i+u-60+NX/2)/(PPD*S0))%360,float(q)))
    return O
if __name__=='__main__':
    R=[(a,min(a+260,4162)) for a in range(58,4162,260)]
    with Pool(4) as P:
        F=dict(x for l in P.map(strips,R,1) for x in l); K=sorted(F); ch=[[(k,F[k]) for k in K[i:i+260]] for i in range(0,len(K),260)]; T=acc([(h,F[k]) for k,h in KNOWN.items()])
        for it in range(4):
            Z={k:(h,s) for l in P.map(find,[(T,c) for c in ch],1) for k,h,s in l}; good=[(Z[k][0],F[k]) for k in K if Z[k][1]>(.72 if it<2 else .62)]; print('round',it,'good',len(good),'of',len(K),'mean %.3f'%np.mean([Z[k][1] for k in K]),flush=True); T=acc(good) if it<3 else T
    np.savez('projects/ny27/at/t/compass.npz',k=np.array(K),h=np.array([Z[k][0] for k in K]),s=np.array([Z[k][1] for k in K]),T=T); cv2.imwrite('projects/ny27/at/t/comp_T.png',np.clip(T*4,0,255))
