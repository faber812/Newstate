# the caption strip of every kill over time, from the recording as the film uses it
import sys; sys.path[:0]=['projects/ny27/at']; from base import *; from clock import *; from cap7 import fix; import bright
from concurrent.futures import ThreadPoolExecutor
CAPW=dict(k1=312,k2=402,k3=304,k4=336,k5=224,k6=316,k7=378,k8=300,k9=190,k10=262); LUT=np.power(np.arange(256)/255.,2.2).astype(np.float32)
def one(k):
    s=KSRC[k]; y0,y1=(805,897) if k=='k10' else (657,747); R={}; O=[]; T=list(range(-32 if k=='k7' else -4,44,4))
    for i,f in enumerate(rd(s-34,min(s+130,4162))):
        j=s-34+i; f=fix(f,j); z=LUT[f[682:722,960-CAPW[k]:960+CAPW[k]] if k!='k10' else f[830:872,960-CAPW[k]:960+CAPW[k]]]; v=np.power(z@LUM,1/2.2); R[j-s]=(round(float(np.median(v)),2),round(float(np.percentile(v,97)),2),round(float(v.std()),2))
        if j-s in T: n=np.empty((y1-y0,820,3),np.float32); bright.sdr(LUT[f[y0:y1,550:1370]].copy(),bright.HLG,n); g=(np.clip(n,0,1)**(1/2.2)*255).astype(np.uint8)[...,::-1].copy(); cv2.putText(g,'%s %+d'%(k,j-s),(4,14),0,.5,(0,255,255),1); O.append(cv2.resize(g,(410,(y1-y0)//2),interpolation=cv2.INTER_AREA))
    return k,R,O
with ThreadPoolExecutor(4) as ex: Z=list(ex.map(one,KILL))
for k,R,O in Z: print(k,'median/p97:',' '.join('%d:%.2f/%.2f'%(j,R[j][0],R[j][1]) for j in sorted(R) if -30<=j<=128 and j%4==0))
n=max(len(O) for _,_,O in Z); blank=np.zeros((46,410,3),np.uint8); cols=[]
for k,R,O in Z: O=[cv2.resize(o,(410,46)) for o in O]; O+= [blank]*(n-len(O)); cols.append(np.vstack(O))
cv2.imwrite('projects/ny27/at/t/strips.jpg',np.vstack([np.hstack(cols[:5]),np.hstack(cols[5:])]),[1,90])
