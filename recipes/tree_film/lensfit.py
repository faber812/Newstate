"""kill 5: where the picture in the scope ends on every source frame: ellipse (cx, cy, half width), height 1.222 times that"""
import sys; sys.path[:0]=['projects/ny27','.']; import cv2,numpy as np,json
from kills import *
from scipy.optimize import least_squares
K=Kill('k5'); R={}
for k in range(1875,1892):
    f=np.asarray(K.png(k),np.float32); l=cv2.GaussianBlur(cv2.dilate(f.max(-1),np.ones((9,9))),(0,0),3); a,b=RING[k]; c=(a+b)/2; w=(b-a)/2; pts=[]
    for y in range(300,860,14):
        if 560<y<700: continue                              # the bar of the caption
        h=w*.62*np.sqrt(max(1-((y-542)/(w*.62*1.222))**2,0))
        if h<60: continue
        row=l[y]; mid=np.median(row[int(c-h*.6):int(c+h*.6)]); th=max(.35*mid,26)
        xs=np.arange(int(c-h-70),int(c)); on=np.where(row[xs]>th)[0]
        if len(on) and on[0]>3 and not (y>760 and xs[on[0]]<900): pts.append((xs[on[0]],y,-1))
        xs=np.arange(int(c+h+70),int(c),-1); on=np.where(row[xs]>th)[0]
        if len(on) and on[0]>3 and y<740: pts.append((xs[on[0]],y,1))
    p=np.array(pts,float)
    def e(q): return np.hypot((p[:,0]-q[0])/q[2],(p[:,1]-q[1])/(q[2]*1.13))-1
    s=least_squares(e,(c,542.,w*.58),loss='soft_l1',f_scale=.03); R[k]=[float(v) for v in s.x]; print(k,[round(v) for v in s.x],'tube',a,b,'n',len(p),'err %.3f'%np.median(np.abs(e(s.x))))
json.dump(R,open(T+'lens5.json','w')); O=[]
for k in (1876,1878,1879,1881,1882,1884,1887,1890):
    g=K.png(k)[...,::-1].copy(); x,y,w=R[k]; cv2.ellipse(g,(int(x),int(y)),(int(w),int(w*1.13)),0,0,360,(0,255,0),2); g=cv2.resize(g[60:1080,250:1650],(700,510),interpolation=cv2.INTER_AREA); cv2.putText(g,str(k),(8,24),0,.7,(0,255,255),2); O.append(g)
cv2.imwrite('projects/ny27/tmp/v0.jpg',np.vstack([np.hstack(O[i:i+4]) for i in (0,4)]),[1,88])
