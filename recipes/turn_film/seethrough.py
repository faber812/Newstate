"""T (how much of the scene shows through the interface) and C (what the interface adds) at 1920x1080 from cl/hud_<kind>.npz.  python seethrough.py plain|zone -> cl/tc_<kind>.npz"""
import sys,cv2,numpy as np
def make(kind):
    z=np.load(f'projects/edit04/cl/hud_{kind}.npz'); mean=z['mean'].astype(np.float32); sd=z['sd'].astype(np.float32); e=z['e'].astype(np.float32); act=z['act'].astype(np.float32); fill=z['fill']
    # thin outlines of round buttons: everything inside a closed outline belongs to the button
    hud=((e>4.2)&(e>.22*act)).astype(np.uint8)*255; n,lab,st,_=cv2.connectedComponentsWithStats(hud); hud[np.isin(lab,np.where(st[:,4]<40)[0])]=0
    hud=cv2.morphologyEx(hud,cv2.MORPH_CLOSE,np.ones((9,9),np.uint8)); c,_=cv2.findContours(hud,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE); big=np.zeros_like(hud)
    for q in c:
        x,y,w,h=cv2.boundingRect(q)
        if w*h>300: cv2.drawContours(big,[q],-1,255,-1)
    big=cv2.dilate(big,np.ones((7,7),np.uint8))|fill; free=(big==0).astype(np.float32)
    def spread(v,s): return cv2.GaussianBlur(v*(free if v.ndim==2 else free[...,None]),(0,0),s)/np.maximum(cv2.GaussianBlur(free,(0,0),s),1e-4)[...,None][...,0 if v.ndim==2 else slice(None)]
    so=spread(sd,60); mo=spread(mean,60); T=np.clip(cv2.GaussianBlur(sd,(0,0),1.2)/so,0,1); T=np.where(free>0,1,T); C=np.clip(mean-T[...,None]*mo,0,255); C[free>0]=0
    np.savez_compressed(f'projects/edit04/cl/tc_{kind}.npz',T=T.astype(np.float16),C=C.astype(np.float16),big=big)
if __name__=='__main__': make(sys.argv[1])
