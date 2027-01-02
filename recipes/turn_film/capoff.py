"""The caption of the fifth kill lifted off the roof frames in the same way: plate measured across its edges, letters as their own layer.
python capoff.py fit | python capoff.py show k k -> tmp/cp.jpg ; off(k,f) gives the strip"""
import sys,os,cv2,numpy as np; sys.path[:0]=['projects/edit04','.']
from sheet import rd
FN='projects/edit04/cl/capoff.npz'; Y0,Y1,X0,X1=636,770,690,1230; W=X1-X0
def rows(F):
    """edges of the plate: where the picture darkens in every frame"""
    q=np.stack([f[:,900:1180].mean((1,2)) for f in F]); r=np.median(q[:,1:]/np.maximum(q[:,:-1],1),0); return r
if __name__=='__main__' and sys.argv[1]=='fit':
    F=[f[Y0:Y1,X0:X1].astype(np.float32).copy() for k,f in rd(1932,2006,1,1920,1080)]; F=np.stack(F); r=np.median(F[:,1:,210:490].mean((2,3))/np.maximum(F[:,:-1,210:490].mean((2,3)),1),0); up=[(Y0+1+i,round(float(r[i]),2)) for i in np.argsort(r)[:4]]; dn=[(Y0+1+i,round(float(r[i]),2)) for i in np.argsort(-r)[:4]]; print('edge above',up,'below',dn)
    T,B=664,739; print('plate',T,B)
    c=np.median(F[:,:,:].mean(-1),0); l=np.median(F[:,T+8-Y0:B-8-Y0].mean((1,3))/np.maximum(.5*(F[:,T-10-Y0:T-4-Y0].mean((1,3))+F[:,B+4-Y0:B+10-Y0].mean((1,3))),1),0); print('across',[(X0+i,round(float(l[i]),2)) for i in range(0,W,20)])
    In,Out=[],[]
    for f in F:
        for a,b in ((T-7-Y0,T+4-Y0),(B+4-Y0,B-7-Y0)): Out.append(f[a:a+3].mean(0)); In.append(f[b:b+3].mean(0))
    In,Out=np.array(In),np.array(Out); g=np.ones((W,3),np.float32); o=np.zeros((W,3),np.float32)
    def fit(x,y):
        a,b=.6,0.
        for _ in range(25): w=1/(1+((y-a*x-b)/6)**2); M=np.array([[(w*x*x).sum(),(w*x).sum()],[(w*x).sum(),w.sum()]]); a,b=np.linalg.solve(M,[(w*x*y).sum(),(w*y).sum()])
        return a,b
    s=slice(60,480); cen=[fit(Out[:,s,c].ravel(),In[:,s,c].ravel()) for c in range(3)]; print('centre',np.round(cen,2).tolist())
    prof=np.ones(W,np.float32)
    for x in range(W): q=[fit(Out[:,max(x-5,0):x+6,c].ravel(),In[:,max(x-5,0):x+6,c].ravel())[0] for c in range(3)]; prof[x]=np.mean([(1-q[c])/(1-cen[c][0]) for c in range(3)])
    xs=np.arange(W)+X0; l=np.median(np.abs(np.diff(F[:,T+6-Y0:T+14-Y0].mean((1,3)),axis=1)),0); e0=int(np.argmax(l[10:60]))+10+X0; e1=int(np.argmax(l[470:530]))+470+X0; print('left and right edge',e0,e1); prof=np.clip(np.minimum((xs-e0+1.5)/4,(e1+2.5-xs)/4),0,1).astype(np.float32)
    for c in range(3): g[:,c]=1-(1-cen[c][0])*prof; o[:,c]=cen[c][1]*prof
    # letters
    R=F[:,T+2-Y0:B-2-Y0]; U=(R-o)/g; h=B-T-4; a=np.median(U[:,1:7],1); b=np.median(U[:,-7:-1],1); t=(np.arange(h)/(h-1))[None,:,None,None]; P=(a[:,None]*(1-t)+b[:,None]*t)*g+o; top=np.median([cv2.morphologyEx(q.mean(-1),cv2.MORPH_TOPHAT,np.ones((1,17),np.uint8)) for q in R],0); L=(top>35).astype(np.uint8); C=np.percentile(np.median(R,0)[L>0],85,0); m3=np.clip(np.median((R-P)/np.maximum(C-P,15),0),0,1); k=cv2.dilate(((m3.mean(-1)>.3)&(cv2.dilate(L,np.ones((5,5),np.uint8))>0)).astype(np.uint8),np.ones((9,9),np.uint8)); k=cv2.dilate(k,np.ones((5,5),np.uint8)); m3=np.where(k[...,None]>0,m3,0); m3[m3<.015]=0; print('letter colour',C.round(),'share',round(float((m3.mean(-1)>.4).mean()),3)); np.savez(FN,T=T,B=B,g=g,o=o,m3=m3.astype(np.float32),C=C.astype(np.float32)); cv2.imwrite('projects/edit04/tmp/capm.jpg',cv2.resize((m3.mean(-1)*255).astype(np.uint8),None,fx=3,fy=3))
_z={}
def off(f):
    """recorded BGR frame -> strip Y0..Y1, X0..X1 without the caption"""
    if not _z: _z.update(np.load(FN))
    T,B=int(_z['T']),int(_z['B']); g,o,m3,C=_z['g'],_z['o'],_z['m3'],_z['C']; q=f[Y0:Y1,X0:X1].astype(np.float32); ys=np.arange(Y0,Y1); r=np.clip(np.minimum((ys-T+1.5)/3,(B+.5-ys)/3),0,1)[:,None,None].astype(np.float32); M=np.zeros((Y1-Y0,W,3),np.float32); M[T+2-Y0:B-2-Y0]=m3; q=(q-M*C)/np.maximum(1-M,.3); G_=1-(1-g[None])*r; w=(q-o[None]*r)/G_; w=np.clip(w,0,255).astype(np.float32); amp=(1/G_-1).mean(-1); k=np.clip(amp/1.5,0,1)[...,None]*.7; w=w*(1-k)+cv2.bilateralFilter(w,5,18,1.8)*k
    l=(M.mean(-1)>.45).astype(np.uint8); l=cv2.dilate(l,np.ones((3,3),np.uint8)); e=((r[...,0]>.02)&(r[...,0]<.98)&(np.abs(1-g.mean(-1))[None]>.08)).astype(np.uint8); e=np.broadcast_to(e,l.shape); l=l|e; v=cv2.inpaint(w.astype(np.uint8),l.astype(np.uint8),4,cv2.INPAINT_TELEA).astype(np.float32); s=cv2.GaussianBlur(l.astype(np.float32),(0,0),.8)[...,None]; w=w*(1-s)+v*s
    # colour in the line of letters comes from just above and below it
    a,b=685-Y0,719-Y0; m=lambda q: cv2.GaussianBlur(np.median(q,0)[None],(0,0),1.6)[0]; ca,cb=m(w[a-6:a]),m(w[b:b+6]); t=((np.arange(a,b)-a)/(b-a))[:,None,None]; c=ca[None]*(1-t)+cb[None]*t; K=np.array([.114,.587,.299],np.float32); lc=c@K; lw=w[a:b]@K; cw=w[a:b]/np.maximum(lw,8)[...,None]; cc=c/np.maximum(lc,8)[...,None]; far=np.abs(cw-cc).max(-1); z=(M[a:b].mean(-1)>.02).astype(np.float32); z=cv2.GaussianBlur(cv2.dilate(z,np.ones((7,7),np.uint8)),(0,0),2)[...,None]; yel=np.clip((np.minimum(cw[...,1],cw[...,2])-cw[...,0]-.12)/.2,0,1)[...,None]; z=z*np.maximum(yel,.25); w[a:b]=w[a:b]*(1-z)+(lw[...,None]*cc)*z; return np.clip(w,0,255)
if __name__=='__main__' and sys.argv[1]=='show':
    O=[]
    for k in map(int,sys.argv[2:]): f=next(rd(k,k+1,1,1920,1080))[1].copy(); a=f[620:780,660:1260].copy(); f[Y0:Y1,X0:X1]=off(f); O.append(np.hstack([a,f[620:780,660:1260]]))
    cv2.imwrite('projects/edit04/tmp/cp.jpg',np.vstack(O),[1,92])
