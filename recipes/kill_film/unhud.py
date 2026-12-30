"""Takes the interface off a scene. Every see-through button is fitted to the scene (how much it hides, how much it adds), solid panels are filled from around.
U = Unhud([frames of the scene]); clean = U(frame, amount 0..1, keep=[boxes that stay])"""
import numpy as np, cv2
dog=lambda q:cv2.GaussianBlur(q,(0,0),1.0)-cv2.GaussianBlur(q,(0,0),4.)
class Unhud:
    def __init__(s, sample, W=1920, H=1080):
        z=np.load('projects/film02/tmp/hud.npz'); q=lambda a,i=cv2.INTER_CUBIC:cv2.resize(a.astype(np.float32),(W,H),interpolation=i); T,C=np.clip(q(z['T']),0.02,1),q(z['C']); fill=cv2.resize(z['fill'],(W,H),interpolation=cv2.INTER_NEAREST); n,lab,st,_=cv2.connectedComponentsWithStats(fill); s.T=np.ones((H,W),np.float32); s.C=np.zeros((H,W,3),np.float32); s.bad=np.zeros((H,W),np.uint8); F=[f.astype(np.float32) for f in sample]; s.k={}
        for i in range(1,n):
            x,y,w,h,a=st[i]
            if a<120: continue
            x0,y0,x1,y1=max(x-8,0),max(y-8,0),min(x+w+8,W),min(y+h+8,H); m=lab[y0:y1,x0:x1]==i; t=T[y0:y1,x0:x1]; c=C[y0:y1,x0:x1]
            if np.median(t[m])>.40:
                cg=c.mean(-1).astype(np.float32); mm=(cv2.dilate(m.astype(np.uint8),np.ones((5,5),np.uint8))>0); ks=[float(v) for v in np.arange(0,1.51,.1)]; R=[]
                for f in F:                                          # its strength is where the picture under it stops looking like the button
                    g=f[y0:y1,x0:x1].mean(-1).astype(np.float32); u=[((g-k*cg)/np.clip(1-k*(1-t),.12,1)).astype(np.float32) for k in ks]; bg=cv2.GaussianBlur(u[8],(0,0),12); p=dog((cg-(1-t)*bg).astype(np.float32))*mm; R.append([(np.clip(dog(q),-25,25)*p).sum()/((p*p).sum()+1e-6) for q in u])
                r=np.median(np.array(R),0); j=np.where(r<=0)[0]; kt=1.0 if not len(j) else 0. if j[0]==0 else ks[j[0]-1]+.1*r[j[0]-1]/(r[j[0]-1]-r[j[0]]+1e-9); kt=float(min(kt,1.12)); kc=kt
                tk=np.clip(1-kt*(1-t),.12,1); s.T[y0:y1,x0:x1]=np.where(m,tk,s.T[y0:y1,x0:x1]); s.C[y0:y1,x0:x1]=np.where(m[...,None],kc*c,s.C[y0:y1,x0:x1]); s.k[(int(x+w/2),int(y+h/2))]=(round(kt,2),round(kc,2)); hard=((tk<.45)|(np.abs(cv2.Laplacian(cv2.GaussianBlur(tk.astype(np.float32),(0,0),1),cv2.CV_32F))>.035))&m
            else: hard=m
            s.bad[y0:y1,x0:x1]|=hard.astype(np.uint8)
        s.bad=cv2.dilate(s.bad,np.ones((5,5),np.uint8)); s.W,s.H=W,H
    def solid(s,*boxes):
        for x0,y0,x1,y1 in boxes: s.bad[y0:y1,x0:x1]=1
        return s
    def __call__(s,f,k=1.,keep=(),extra=None):
        w=((f.astype(np.float32)-s.C)/s.T[...,None]).clip(0,255); bad=s.bad.copy()
        if extra is not None: bad|=extra.astype(np.uint8)
        sm=cv2.resize(w,(s.W//4,s.H//4),interpolation=cv2.INTER_AREA).astype(np.uint8); b=(cv2.resize(bad*255,(s.W//4,s.H//4),interpolation=cv2.INTER_AREA)>40).astype(np.uint8); i=cv2.resize(cv2.inpaint(sm,b,4,cv2.INPAINT_TELEA),(s.W,s.H),interpolation=cv2.INTER_CUBIC).astype(np.float32); m=cv2.GaussianBlur(bad.astype(np.float32),(0,0),1.6)[...,None]; o=w*(1-m)+i*m
        a=np.full((s.H,s.W,1),float(k),np.float32)
        for x0,y0,x1,y1 in keep: a[y0:y1,x0:x1]=0
        if len(keep): a=cv2.GaussianBlur(a,(0,0),3)[...,None]
        return f*(1-a)+o*a
if __name__=='__main__':
    import sys,time; sys.path.insert(0,'.'); from studio.video import frames; O=[]
    for ts,t in (((5.6,5.7,5.8,5.9,6.0),5.95),((42,42.3,42.6,43,44.6),44.5)):
        F=[next(frames('projects/drop01/src.mp4',1920,1080,x-.004,1,fps=60)) for x in ts]; a=time.time(); U=Unhud(F); b=time.time(); f=next(frames('projects/drop01/src.mp4',1920,1080,t-.004,1,fps=60)); r=U(f); print('fit %.1fs, frame %.2fs'%(b-a,time.time()-b),U.k); O+=[f,r.astype(np.uint8)]
    cv2.imwrite('projects/film02/lab/t/unhud.jpg',np.vstack([np.hstack([cv2.resize(x,(960,540),interpolation=cv2.INTER_AREA) for x in O[i:i+2]]) for i in (0,2)])[...,::-1],[1,90])
