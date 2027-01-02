"""The world changes round the man: a ring of light runs over the real ground away from him, behind it lies the next place.
wave.py still out.jpg F ...  |  run part/n       film frames F0..F1-1 show A = F+OA turning into B = F+OB"""
import sys,cv2,numpy as np; sys.path[:0]=['projects/bad05','.']
from sheet import rd
from dp import get
F0,F1,OA,OB=880,913,922,1039
P='/home/user/Newstate/projects/bad05/'
lin=lambda x:np.power(np.clip(x,0,255)/255,2.2); srgb=lambda x:np.power(np.clip(x,0,1),1/2.2)*255
def dist(k):
    """log distance, 0 at the man, about 1 at the horizon, going on up the sky"""
    d=sum(get(q)*w for q,w in ((k-1,.25),(k,.5),(k+1,.25))) if k-1 in OK and k+1 in OK else get(k); d=cv2.resize(d,(1920,1080),interpolation=cv2.INTER_CUBIC); e=.03; z=np.log((1+e)/(np.clip(d,0,1.3)+e))/np.log((1+e)/e); far=np.clip((.045-d)/.04,0,1); y=np.arange(1080,dtype=np.float32)[:,None]; yh=np.array([np.argmax(c) for c in (far[::-1]<.5).T[::16].T.T]) if 0 else 380.; up=np.clip((yh-y)/yh,0,1); return (z+far*(.06+.42*up)).astype(np.float32)
import os; OK={int(f[:-4]) for f in os.listdir(P+'dp')}
_r=np.random.default_rng(3); _n=sum(cv2.resize(_r.standard_normal((a,b)).astype(np.float32),(1920,1080),interpolation=cv2.INTER_CUBIC)*w for a,b,w in ((9,16,1.),(27,48,.5),(81,144,.22)))
def front(F): u=np.clip((F-F0+.5)/(F1-F0),0,1); return -.06+1.04*u
def mixit(a,b,ka,kb,F):
    za,zb=dist(ka),dist(kb); z=np.minimum(za,zb)+_n*.010; f=front(F); w=.016+.02*max(f,0); m=np.clip((f-z)/w+.5,0,1); m=m*m*(3-2*m); m=m[...,None]
    A,B=lin(a),lin(b); o=A*(1-m)+B*m; d=f-np.where(m[...,0]>.5,zb,za)          # the light: a thin crest and a glow that dies away behind it
    g=np.exp(-(d/.018)**2)*.9+np.where(d>0,np.exp(-d/.10),np.exp(d/.02))*.34; g*=np.clip(1.25-f,0,1)*np.clip((f+.10)/.12,0,1); o=o*(1+1.5*g[...,None]*np.float32([.62,.86,1.15]))+g[...,None]**2*np.float32([.05,.11,.19])*.6; return srgb(o)
def made(F):
    fa=fb=None
    for _,f in rd(F+OA,F+OA+1,1,1920,1080): fa=f
    for _,f in rd(F+OB,F+OB+1,1,1920,1080): fb=f
    return mixit(fa,fb,F+OA,F+OB,F)
if __name__=='__main__':
    if sys.argv[1]=='still':
        O=[]
        for F in map(int,sys.argv[3:]): q=cv2.resize(np.clip(made(F),0,255).astype(np.uint8),(640,360),interpolation=cv2.INTER_AREA); cv2.putText(q,str(F),(8,350),0,.8,(0,255,255),2); O.append(q)
        while len(O)%3: O.append(O[0]*0)
        cv2.imwrite(sys.argv[2],np.vstack([np.hstack(O[i:i+3]) for i in range(0,len(O),3)]),[1,90])
    else:
        p,n=(int(v) for v in sys.argv[2].split('/')); a=F0+(F1-F0)*p//n; b=F0+(F1-F0)*(p+1)//n
        for (i,fa),(j,fb) in zip(rd(a+OA,b+OA,1,1920,1080),rd(a+OB,b+OB,1,1920,1080)): F=i-OA; cv2.imwrite(P+f'f/{F:05d}.jpg',np.clip(mixit(fa,fb,i,j,F),0,255).astype(np.uint8),[1,97,cv2.IMWRITE_JPEG_SAMPLING_FACTOR,0x111111])
        print('WAVEDONE',a,b)
