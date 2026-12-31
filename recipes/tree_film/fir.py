"""Fir branches as geometry: stems, folded needles and snow lying on top. python fir.py -> tmp/fir.npz"""
import numpy as np, math
from scipy.ndimage import gaussian_filter
from skimage.measure import marching_cubes
UP=np.array([0,0,1.])
def nrm(v): return v/np.maximum(np.linalg.norm(v,axis=-1,keepdims=True),1e-9)
def stem(p,d,L,droop,n,rng):
    """polyline: starts at p along d, bends down by droop and wanders a little"""
    P=[np.array(p,float)]; d=nrm(np.array(d,float)); st=L/n
    for i in range(n): d=nrm(d+np.array([0,0,-droop/n])+rng.normal(0,.018,3)); P.append(P[-1]+d*st)
    return np.array(P)
def branch(L,rng):
    S=[(stem((0,0,0),(1,0,.05),L,.16,26,rng),.0048,.0016)]; M=S[0][0]
    side=1; x=.13*L
    while x<.965*L:
        i=x/L*26; j=int(i); p=M[j]+(M[min(j+1,26)]-M[j])*(i-j); f=nrm(M[min(j+1,26)]-M[j]); s=np.cross(UP,f); a=math.radians(rng.uniform(44,58)); l=(.52*L*(1-x/L)**.72+.035)*rng.uniform(.82,1.12)
        d=f*math.cos(a)+side*s*math.sin(a)+UP*rng.uniform(-.06,.12); n=max(5,int(l/.02)); Q=stem(p,d,l,.10,n,rng); S.append((Q,.0026,.0011))
        y=.055; sd=1
        while l>.12 and y<l*.86:
            i2=y/l*n; j2=int(i2); q=Q[j2]+(Q[min(j2+1,n)]-Q[j2])*(i2-j2); f2=nrm(Q[min(j2+1,n)]-Q[j2]); s2=np.cross(UP,f2); a=math.radians(rng.uniform(42,55)); l2=(.42*(l-y)+.025)*rng.uniform(.8,1.1); S.append((stem(q,f2*math.cos(a)+sd*s2*math.sin(a)+UP*rng.uniform(-.05,.1),l2,.06,max(4,int(l2/.02)),rng),.0019,.0009)); sd=-sd; y+=rng.uniform(.026,.036)
        side=-side; x+=rng.uniform(.024,.034)
    return S
def tube(P,r0,r1,k=5):
    n=len(P); T=nrm(np.gradient(P,axis=0)); A=nrm(np.cross(T,np.where(np.abs(T[:,2:3])>.9,[1.,0,0],[0,0,1.]))); B=np.cross(T,A); r=np.linspace(r0,r1,n)[:,None,None]; a=np.arange(k)/k*2*np.pi
    V=P[:,None]+r*(np.cos(a)[None,:,None]*A[:,None]+np.sin(a)[None,:,None]*B[:,None]); i,j=np.meshgrid(np.arange(n-1),np.arange(k),indexing='ij'); q=lambda i,j:i*k+j%k
    return V.reshape(-1,3),np.stack([q(i,j),q(i,j+1),q(i+1,j+1),q(i+1,j)],-1).reshape(-1,4)
def needles(P,rng,per_m,ln=.021,w=.00185):
    seg=np.linalg.norm(np.diff(P,axis=0),axis=1); c=np.r_[0,np.cumsum(seg)]; L=c[-1]; n=int(L*per_m)+26; s=np.sort(np.r_[rng.uniform(0,L,n-26),L-rng.uniform(0,.006,26)]); i=np.clip(np.searchsorted(c,s)-1,0,len(seg)-1); t=((s-c[i])/seg[i])[:,None]; p=P[i]+(P[i+1]-P[i])*t; f=nrm(P[i+1]-P[i]); sd=nrm(np.cross(UP,f)); up=np.cross(f,sd)
    a=rng.normal(0,1,n)*.78; a=np.where(rng.random(n)<.72,np.sign(a+1e-9)*rng.uniform(.75,1.75,n),a); rad=np.cos(a)[:,None]*up+np.sin(a)[:,None]*sd; tip=np.clip((L-s)/.012,0,1)[:,None]; fw=.62+.9*(1-tip)*rng.uniform(.3,1.4,(n,1)); d=nrm(f*fw+rad*(.35+.55*tip)+rng.normal(0,.09,(n,3))+UP*.10)
    l=ln*rng.uniform(.78,1.12,(n,1))*(.62+.38*tip)*(1-.18*np.abs(np.cos(a))[:,None]); wv=nrm(np.cross(d,rad+1e-6)); nu=np.cross(wv,d); nu*=np.sign((nu*rad).sum(1,keepdims=True)+1e-9); V=[]
    for u,ww,b in ((0,.55,0),(.5,1.,.05),(1.,.12,.13)):
        q=p+d*l*u+UP*l*b
        for e in (-1,0,1): V.append(q+wv*(w*.5*ww*e)+nu*(w*.26*ww*(abs(e)-.5)))
    V=np.stack(V,1); F=np.array([[0,1,4,3],[1,2,5,4],[3,4,7,6],[4,5,8,7]]); v=np.repeat(rng.random(n),9)
    return V.reshape(-1,3),(F[None]+np.arange(n)[:,None,None]*9).reshape(-1,4),v
def snow(S,rng,vox=.0026):
    A=np.concatenate([s[0] for s in S]); lo=A.min(0)-[.03,.03,.02]; hi=A.max(0)+[.03,.03,.05]; n=np.ceil((hi-lo)/vox).astype(int); G=np.zeros(n,np.float32)
    big=gaussian_filter(rng.normal(0,1,n//6+2).astype(np.float32),3.2); big/=big.std()
    for P,r0,_ in S:
        seg=np.linalg.norm(np.diff(P,axis=0),axis=1); c=np.r_[0,np.cumsum(seg)]; k=max(3,int(c[-1]/.0045)); s=np.linspace(0,c[-1]*.97,k); Q=np.stack([np.interp(s,c,P[:,a]) for a in range(3)],1)+rng.normal(0,.0026,(k,3))*[1,1,.4]
        for q in Q:
            b=big[tuple(np.minimum(((q-lo)/vox/6).astype(int),np.array(big.shape)-1))]; a=np.clip(.62+.62*b,0,1.25)
            if a<.12: continue
            r=(.0092+.0052*a)*rng.uniform(.85,1.2); q=q+UP*(.0085+.004*a); i=((q-lo)/vox); R=int(r*2/vox)+1; i0=np.maximum(i.astype(int)-R,0); i1=np.minimum(i.astype(int)+R+2,n); g=np.meshgrid(*[np.arange(u,v) for u,v in zip(i0,i1)],indexing='ij'); dz=(g[2]-i[2])*vox; d2=((g[0]-i[0])*vox)**2+((g[1]-i[1])*vox)**2+(dz*np.where(dz>0,1.15,2.1))**2; G[i0[0]:i1[0],i0[1]:i1[1],i0[2]:i1[2]]+=a*np.exp(-d2/(r*r)*1.6)
    G=G+gaussian_filter(rng.normal(0,1,n).astype(np.float32),1.6)*1.15*(G>.05); G=gaussian_filter(np.minimum(G,1.6),.8); V,F,_,_=marching_cubes(G,.52); return V*vox+lo,F
if __name__=='__main__':
    O={}
    for k,L in enumerate((.62,.62,.56,.50,.42)):
        rng=np.random.default_rng(70+k); S=branch(L,rng); V,F,A=[],[],[]; o=0
        for P,r0,r1 in S:
            v,f,a=needles(P[1:] if r0>.004 else P,rng,1180); V.append(v); F.append(f+o); A.append(a); o+=len(v)
        O[f'nv{k}'],O[f'nf{k}'],O[f'na{k}']=[np.concatenate(z) for z in (V,F,A)]; V,F=[],[]; o=0
        for P,r0,r1 in S: v,f=tube(P,r0,r1); V.append(v); F.append(f+o); o+=len(v)
        O[f'sv{k}'],O[f'sf{k}']=np.concatenate(V),np.concatenate(F); O[f'wv{k}'],O[f'wf{k}']=snow(S,rng); O[f'pt{k}']=np.concatenate([s[0][1::2] for s in S]); O[f'tip{k}']=S[0][0][-3]; O[f'L{k}']=L
        print(k,'stems',len(S),'needles',len(O[f'na{k}'])//9,'snow faces',len(O[f'wf{k}']))
    np.savez('projects/ny27/tmp/fir.npz',**O)
