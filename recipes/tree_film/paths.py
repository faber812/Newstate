"""Camera paths through the tree -> tmp/path_*.json (x,y,z, target, lens, f-stop, focus) and the film frame of every key"""
import json,numpy as np
from scipy.interpolate import PchipInterpolator as PI
P='projects/ny27/tmp/'; B=np.array(json.load(open(P+'scene.json'))['balls'])
nrm=lambda v:np.asarray(v,float)/np.linalg.norm(v)
def front(i,d,u=(-.10,-1.,.03)): return B[i,:3]+nrm(u)*d
def build(K,T,keys,name):
    """K: rows time, cam xyz, target xyz, lens, fstop, focus"""
    K=np.array(K,float); f=PI(K[:,0],K[:,1:],axis=0); json.dump(f(np.array(keys,float)).tolist(),open(P+f'path_{name}.json','w')); json.dump([int(k) for k in keys],open(P+f'key_{name}.json','w')); print(name,len(keys)); return f
def row(t,c,tg,ln,fs,i): return [t,*c,*tg,ln,fs,np.linalg.norm(np.array(c)-B[i,:3])-B[i,3]*.75]
H=18; b=B[H,:3]
A=[row(0,(-.70,-.98,.95),(-.17,-.50,1.06),50,2.,17),row(90,(-.34,-1.20,1.01),(.0,-.53,1.065),50,2.,18),row(160,(-.02,-1.16,1.055),b+[-.02,0,0],50,2.,18),row(200,front(H,.47),b,50,2.2,18),row(224,front(H,.285),b,50,2.6,18),row(239,front(H,.185),b,50,3.2,18)]
build(A,240,list(range(0,196,4))+list(range(196,240,2))+[239],'A')
# the way out: from the last ball (21) to the whole tree with the figures beside it, 160 frames
L=21; b=B[L,:3]; W=np.array([1.02,-4.95,1.12]); WT=np.array([1.02,0,1.10]); S=PI([0,14,45,80,115,140,160],[0,.035,.24,.62,.89,.972,1.]); d1=float(np.linalg.norm(W-b)); K=[]
for k in range(161):
    s=float(S(k)); d=.185*np.exp(np.log(d1/.185)*s); m=float(np.clip((d-.45)/(d1-.45),0,1)); m=m*m*(3-2*m); u=nrm((-.10,-1.,.03))*(1-m)+nrm(W-b)*m; c=b+nrm(u)*d; tg=b*(1-m)+WT*m; K.append([k,*c,*tg,50-16*m,3.2-.4*m,(d-.06)*(1-m)+m*(4.95-.45)])
K=np.array(K); f=lambda k:K[int(k),1:]; ks=[0]
while ks[-1]<160:
    k=ks[-1]; n=k+1
    while n<160 and n-k<6 and abs(np.log(np.linalg.norm(f(n+1)[:3]-b)/np.linalg.norm(f(k)[:3]-b)))<.058: n+=1
    ks.append(n)
build(K.tolist(),160,ks,'C')
# from ball to ball
for nm,i,j in (('T1',18,14),('T2',14,13),('T3',13,17),('T4',17,21)):
    a,c=B[i,:3],B[j,:3]; m=(a+c)/2+[0,-.44,.02]; R=[row(0,front(i,.185),a,50,3.2,i),row(14,front(i,.30)*.8+m*.2,a*.86+c*.14,46,2.6,i),row(30,m,(a+c)/2,42,2.2,j),row(46,front(j,.30)*.8+m*.2,c*.86+a*.14,46,2.6,j),row(60,front(j,.185),c,50,3.2,j)]; build(R,60,list(range(0,61,3)),nm)
