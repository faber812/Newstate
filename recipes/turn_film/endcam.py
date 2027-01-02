"""The closing place from a free camera.  E=End(); E.view(C,R,f,wb) -> BGR float picture, inverse distance.  python endcam.py look out.jpg x,y,z,yaw,pitch,f[,wb] ...
Sky: the one of plate A at endless distance.  Shape: the mesh of frame 4196, outlines from its 4K matte.  Colours: plate A, near the player plate B."""
import sys,cv2,numpy as np; sys.path[:0]=['projects/edit04','.']
import mesh,hill2
from hill2 import P,RY
from hlook import R_
W,H=1920,1080
def grow(inv,n=14):
    """distances run a little over the outlines, the matte makes the edge"""
    a=inv.copy(); k=np.ones((3,3),np.float32)
    for _ in range(n): m=(a>0).astype(np.float32); s=cv2.filter2D(a,-1,k,borderType=cv2.BORDER_REPLICATE); c=cv2.filter2D(m,-1,k,borderType=cv2.BORDER_REPLICATE); a=np.where((a<=0)&(c>0),s/np.maximum(c,1),a)
    return a
class End:
    def __init__(s):
        L=np.load('projects/edit04/cl/hL.npz'); b=np.load('projects/edit04/cl/hB.npz'); b0=np.load('projects/edit04/cl/hB0.npz'); q=L['sky'].astype(np.float32); b_=cv2.GaussianBlur(q,(0,0),28); k_=((q-b_).mean(-1)<-9).astype(np.uint8); k_=cv2.GaussianBlur(cv2.dilate(k_,np.ones((11,11),np.uint8)).astype(np.float32),(0,0),3)[...,None]; s.sky=q*(1-k_)+b_*k_; s.B=b['im']; h=(b0['tot'].astype(np.float32)<.02).astype(np.uint8); h[1000:]=0; h|=b['no']; s.Bok=cv2.GaussianBlur(1-cv2.dilate(h,np.ones((25,25),np.uint8)).astype(np.float32),(0,0),6); s.Binv=cv2.GaussianBlur(b['inv'],(0,0),1)
        x,y=np.meshgrid(np.arange(W)+.5,np.arange(H)+.5); s.Bedge=(np.clip(np.minimum(x,W-x)/90,0,1)*np.clip(np.minimum(y,H-y)/60,0,1)).astype(np.float32); s.px=np.stack([x-W/2,y-H/2],-1).astype(np.float32); s.CA,s.RA,s.fA=P.cam(4196); s.CB,s.RB,s.fB=P.cam(4444); s.L=[]; s.far={}
        for n in ('far','tree','tower','crown','land','hut'):
            d=L[n+'_inv']; x0,y0=L[n+'_at']; hh,ww=d.shape; st=12 if n in ('tree','tower','crown') else 2; u=np.minimum(np.arange(0,ww+st,st),ww); v=np.minimum(np.arange(0,hh+st,st),hh); uu,vv=np.meshgrid(u,v); dd=cv2.remap(d,(uu-.5).astype(np.float32),(vv-.5).astype(np.float32),cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE); z=1/np.maximum(dd,1e-4); c=np.stack([(uu+x0-W/2)/s.fA*z,(vv+y0-H/2)/(s.fA*RY)*z,z],-1); X=(c@s.RA+s.CA).astype(np.float32); c0=np.stack([(uu+x0-W/2)/s.fA,(vv+y0-H/2)/(s.fA*RY),np.ones_like(uu,np.float64)],-1)@s.RA; s.L.append((n,X,np.stack([uu-.5,vv-.5],-1).astype(np.float32),L[n+'_im'],L[n+'_al'].astype(np.float32))); s.far[n]=(c0,dict(tree=1/87.,tower=1/64.,crown=1/51.).get(n),float(dd.mean()))
    @staticmethod
    def tap(im,u,v,k=2.,b=cv2.BORDER_REPLICATE):
        """four looks into the 4K picture per pixel"""
        o=0
        for dx,dy in ((-.25,-.25),(.25,-.25),(-.25,.25),(.25,.25)): o=o+cv2.remap(im,((u+.5+dx)*k-.5).astype(np.float32),((v+.5+dy)*k-.5).astype(np.float32),cv2.INTER_LINEAR,borderMode=b).astype(np.float32)
        return o/4
    def view(s,C,R,f,wb=0.,g=1.):
        C=np.asarray(C,np.float64); d=np.stack([s.px[...,0]/f,s.px[...,1]/(f*RY),np.ones((H,W),np.float32)],-1).astype(np.float32)@R.astype(np.float32); q=d@s.RA.T.astype(np.float32); u=W/2+s.fA*q[...,0]/np.maximum(q[...,2],.05)-.5; v=H/2+s.fA*RY*q[...,1]/np.maximum(q[...,2],.05)-.5; out=cv2.remap(s.sky,u.astype(np.float32),v.astype(np.float32),cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE); Z=np.zeros((H,W),np.float32); al=Z.copy()
        for n,X,UV,im,a in s.L:
            if g<1 and s.far[n][1]: c0,d0,d1=s.far[n]; X=(c0/(d0*(1-g)+d1*g)+s.CA).astype(np.float32)
            z,u,v=mesh.draw(X,np.ones(X.shape[:2],bool),UV,C,R,f,jump=1e9); ys,xs=np.where(z>0)
            if not len(ys): continue
            q=slice(ys.min(),ys.max()+1),slice(xs.min(),xs.max()+1); al_=s.tap(a,u[q],v[q],b=cv2.BORDER_CONSTANT)*(z[q]>0); out[q]=out[q]*(1-al_[...,None])+s.tap(im,u[q],v[q])*al_[...,None]; Z[q]=np.where(al_>.5,z[q],Z[q]); al[q]=np.maximum(al[q]*(1-al_),al_)
        if wb>0:
            X=d/np.maximum(Z,1e-4)[...,None]+C.astype(np.float32); q=(X-s.CB.astype(np.float32))@s.RB.T.astype(np.float32); zz=np.maximum(q[...,2],.05); ub=(W/2+s.fB*q[...,0]/zz-.5).astype(np.float32); vb=(H/2+s.fB*RY*q[...,1]/zz-.5).astype(np.float32); ok=(q[...,2]>.1)&(ub>0)&(ub<W-1)&(vb>0)&(vb<H-1)&(Z>0); cb=s.tap(s.B,ub,vb); w=cv2.remap(s.Bok*s.Bedge,ub,vb,cv2.INTER_LINEAR)*ok; iv=cv2.remap(s.Binv,ub,vb,cv2.INTER_LINEAR); w*=np.clip(1-(np.abs(iv*zz-1)-.06)/.08,0,1)*np.clip(al*6-5,0,1); w=(w*wb)[...,None]; out=out*(1-w)+cb*w
        return out,Z
if __name__=='__main__':
    import time
    E=End(); O=[]
    for a in sys.argv[3:]:
        q=list(map(float,a.split(','))); t=time.time(); o,z=E.view(q[:3],R_(q[3],q[4]),q[5],q[6] if len(q)>6 else 0.); print(a,'%.2fs'%(time.time()-t)); o=np.clip(o,0,255).astype(np.uint8); cv2.imwrite(sys.argv[2][:-4]+f'_{len(O)}.png',o) if len(sys.argv)==4 else 0; O.append(cv2.resize(o,(960,540),interpolation=cv2.INTER_AREA))
    while len(O)%2: O.append(O[0]*0)
    cv2.imwrite(sys.argv[2],np.vstack([np.hstack(O[i:i+2]) for i in range(0,len(O),2)]),[1,90])
