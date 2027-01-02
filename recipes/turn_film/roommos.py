"""Ceiling, right wall and floor as flat clean pictures: every frame's camera is found from the front wall, then the surfaces are collected.  -> cl/room3.npz ceil, side, floor (BGR, 200 px per unit), tmp/rm.jpg"""
import sys,cv2,numpy as np; sys.path[:0]=['projects/edit04','.']
from wallmos import clean,bad,W,H
from wallfit import G,px,RY
PP=200; D=4.6
def grids():
    y=-(np.arange(int(D*PP))+.5)/PP; x=-9.+(np.arange(int((G.TR+9.)*PP))+.5)/PP; z=G.ZT-(np.arange(int((G.ZT-G.ZB)*PP))+.5)/PP
    a=np.stack(np.broadcast_arrays(x[None],y[:,None],np.array([[G.ZT]])),-1); b=np.stack(np.broadcast_arrays(np.array([[G.TR]]),y[None],z[:,None]),-1); c=np.stack(np.broadcast_arrays(x[None],y[:,None],np.array([[G.ZB]])),-1); return dict(ceil=a,side=b,floor=c)
def poses():
    q=np.load('projects/edit04/cl/wallH.npz'); K=np.array([[G.cam[2],0,W/2],[0,G.cam[2]*RY,H/2],[0,0,1.]]); P={}
    gx,gz=np.meshgrid(np.linspace(-8.5,1.4,24),np.linspace(G.ZB+.1,G.ZT-.1,9)); X=np.stack([gx.ravel(),0*gx.ravel(),gz.ravel()],1)
    for k,h in zip(q['k'],q['H']):
        p0=px(X,G.cam); u=cv2.perspectiveTransform(p0[None,:,:2],np.linalg.inv(h))[0]; ok=(p0[:,2]>.3)&(u[:,0]>-100)&(u[:,0]<W+100)&(u[:,1]>-100)&(u[:,1]<H+100); _,r,t=cv2.solvePnP(X[ok],u[ok],K,None,flags=cv2.SOLVEPNP_IPPE if False else cv2.SOLVEPNP_ITERATIVE); R=cv2.Rodrigues(r)[0]; e=cv2.projectPoints(X[ok],r,t,K,None)[0][:,0]-u[ok]; P[int(k)]=((-R.T@t)[:,0],R,G.cam[2]); print(int(k),'camera',np.round((-R.T@t)[:,0],2),'error %.2f px'%np.sqrt((e**2).sum(1).mean()))
    return P
if __name__=='__main__':
    P=poses(); gs=grids(); S={n:[] for n in gs}; Q={n:[] for n in gs}
    for k in P:
        if k in (998,996): continue
        r=cv2.imread(f'projects/edit04/tmp/live4k_{k}.png'); F=clean(r); 
        if k<950: F[860:1020,230:1210]=r[860:1020,230:1210]; F[1030:1290,60:620]=r[1030:1290,60:620]
        B=bad(k).astype(np.float32); ex=np.zeros((H,W),np.float32); ex[28:84,620:1300]=1; ex[0:36,980:1110]=1; ex[0:64,126:462]=1; B=np.maximum(B,ex) if True else B
        for n,X in gs.items():
            h,w=X.shape[:2]; q=px(X.reshape(-1,3),P[k]); u,v,d=[q[:,i].reshape(h,w).astype(np.float32) for i in range(3)]; ok=(d>.25)&(u>3)&(u<W-4)&(v>3)&(v<H-4); hid=cv2.remap(B,u-.5,v-.5,cv2.INTER_LINEAR,borderValue=1); du=np.hypot(np.gradient(u,axis=1),np.gradient(v,axis=1)); dv=np.hypot(np.gradient(u,axis=0),np.gradient(v,axis=0)); g=ok*(hid<.03)*np.minimum(np.minimum(du,dv)*2,1.)*(3. if k==1002 else 1.); S[n].append(cv2.remap(F,u*2-.5,v*2-.5,cv2.INTER_LINEAR)); Q[n].append(g.astype(np.float32))
    from pm import one
    O={}
    for n in gs:
        s=np.stack(S[n]); g=np.stack(Q[n]); h,w=g.shape[1:]; out=np.zeros((h,w,3),np.uint8); tot=g.sum(0); g=np.where(g>=.5*g.max(0,keepdims=True),g,0)+1e-12*(g>0)
        for y in range(0,h,80):
            for c in range(3): o=np.argsort(s[:,y:y+80,:,c],0,kind='stable'); xs=np.take_along_axis(s[:,y:y+80,:,c],o,0); ws=np.cumsum(np.take_along_axis(g[:,y:y+80],o,0),0); j=(ws>=ws[-1:]*.5).argmax(0); out[y:y+80,:,c]=np.take_along_axis(xs,j[None],0)[0]
        hole=(tot<=0).astype(np.uint8); print(n,out.shape,'hole %.2f'%hole.mean()); a=cv2.resize(out,None,fx=.5,fy=.5,interpolation=cv2.INTER_AREA).astype(np.float32); M=(cv2.resize(hole.astype(np.float32),(a.shape[1],a.shape[0]),interpolation=cv2.INTER_AREA)>.02).astype(np.uint8); M=cv2.dilate(M,np.ones((3,3),np.uint8)); f=one(a,M,140,3,None) if 0<M.mean()<.8 else a; from pm import smooth; lo=smooth(cv2.GaussianBlur(a,(0,0),9.),cv2.dilate(M,np.ones((25,25),np.uint8))); f=np.where((M>0)[...,None],np.clip((f-cv2.GaussianBlur(f,(0,0),9.))*.8+lo,0,255),f).astype(np.float32); up=cv2.resize(f,(w,h),interpolation=cv2.INTER_CUBIC); m=cv2.GaussianBlur(cv2.dilate(hole,np.ones((5,5),np.uint8)).astype(np.float32),(0,0),2.)[...,None]; O[n]=np.clip(out*(1-m)+up*m,0,255).astype(np.uint8); v=out.copy(); v[hole>0]=(255,0,255); O['v_'+n]=v
    np.savez('projects/edit04/cl/room3.npz',**{n:O[n] for n in gs}); w=1100; cv2.imwrite('projects/edit04/tmp/rm.jpg',np.vstack([cv2.resize(O[n],(w,int(O[n].shape[0]*w/O[n].shape[1]))) for n in ('v_ceil','ceil','v_floor','floor')]+[np.hstack([cv2.resize(O[n],(w//2,500)) for n in ('v_side','side')])]),[1,88])
