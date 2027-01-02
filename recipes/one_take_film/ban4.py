"""The red-zone banner taken out of frames 86-153: its box, glow and letters are measured on frames whose background is known (154-207), undone, and what stays hidden under letters comes from the neighbours.  fit | run -> end/n/k.png (whole pictures)"""
import sys,cv2,numpy as np; sys.path[:0]=['projects/bad05','.']
from sheet import rd
import banner
D='/home/user/Newstate/projects/bad05/'; X0,Y0,X1,Y1=660,24,1260,282; BX=(749,180,1171,253)
def fit():
    a=b=0;n=0
    for i,f in rd(154,206,2,1920,1080): f=f.astype(np.float32); c=banner.clean(i,f.copy()); a=a+f[Y0:Y1,X0:X1]; b=b+np.clip(c[Y0:Y1,X0:X1],0,255); n+=1
    a/=n; b/=n; R=np.float32([38,46,238]); b=cv2.GaussianBlur(b,(0,0),2)          # seen, true
    # seen = true*t + g*R, three channels, two unknowns
    bb=(b*b).sum(-1); br=(b*R).sum(-1); rr=(R*R).sum(); ba=(b*a).sum(-1); ra=(a*R).sum(-1); q=bb*rr-br*br; t=(ba*rr-ra*br)/q; g=(ra*bb-ba*br)/q; y,x=np.mgrid[Y0:Y1,X0:X1].astype(np.float32); inb=(x>=BX[0])&(x<BX[2])&(y>=BX[1])&(y<BX[3])
    ring=~inb&((np.hypot(x-960,(y-145)*.82)>118)|(y<70)); t[ring]=1; g[ring]=0; t=np.clip(t,.1,1); g=np.clip(g,0,1); med=np.median(t[inb]); e=np.abs(t-cv2.medianBlur(t.astype(np.float32),5)); hi=(a.max(-1)-cv2.blur(a.max(-1),(61,1)))
    txt=np.zeros(t.shape,np.uint8); txt[(x>790)&(x<1130)&(y>198)&(y<233)]=1; br_=(a.min(-1)>100)&(a[...,2]>150); tx=cv2.dilate((txt*(a[...,0]>np.median(a[...,0][inb])+14)).astype(np.uint8),np.ones((3,3),np.uint8)); ln=inb&(((y<188)|(y>244)))&(a[...,0]>np.median(a[...,0][inb])+10); tx|=cv2.dilate(ln.astype(np.uint8),np.ones((3,5),np.uint8)); ed=cv2.dilate(inb.astype(np.uint8),np.ones((5,5),np.uint8))-cv2.erode(inb.astype(np.uint8),np.ones((5,5),np.uint8)); tx|=ed; tri=np.zeros(t.shape,np.uint8); cv2.fillPoly(tri,[np.int32([[960-X0,98-Y0],[1000-X0,176-Y0],[920-X0,176-Y0]])],1); tri=cv2.dilate(tri,np.ones((7,7),np.uint8)); tx|=tri
    tb=t.copy(); tb[tx>0]=np.nan; m=(tx==0).astype(np.float32); B=lambda v,s:cv2.GaussianBlur(np.where(tx>0,0,v).astype(np.float32),(0,0),s)/np.maximum(cv2.GaussianBlur(m,(0,0),s),1e-3); 
    def sm(v,where,sg):
        w=((tx==0)&where).astype(np.float32); return cv2.GaussianBlur((v*w).astype(np.float32),(0,0),sg)/np.maximum(cv2.GaussianBlur(w,(0,0),sg),1e-6)
    ins=(x>=BX[0]+6)&(x<BX[2]-6)&(y>=BX[1]+8)&(y<BX[3]-8); ts=np.where(inb,sm(t,ins,16),sm(t,~inb,7)); gs=np.where(inb,sm(g,ins,11),sm(g,~inb,7)); ts[ring]=1; gs[ring]=0; ts=np.where(inb,np.clip(ts,.38,.52),np.clip(ts,.3,1))
    print('box lets through %.2f'%med); np.savez_compressed(D+'trk/ban4.npz',t=ts.astype(np.float32),g=gs.astype(np.float32),R=R,hid=tx); v=[np.dstack([ts*255]*3),np.dstack([gs*255]*3),np.dstack([tx*255.]*3),a,b]; cv2.imwrite(D+'tmp/ban5.jpg',np.vstack([np.clip(q,0,255).astype(np.uint8) for q in v]),[1,92])
def undo(f):
    
    z=getattr(undo,'z',None)
    if z is None:
        z=undo.z=dict(np.load(D+'trk/ban4.npz')); q=np.load(D+'trk/ban4s.npy') if __import__('os').path.exists(D+'trk/ban4s.npy') else np.float32([1,1]); y,x=np.mgrid[Y0:Y1,X0:X1]; inb=(x>=BX[0])&(x<BX[2])&(y>=BX[1])&(y<BX[3]); z['t']=np.where(inb,z['t']*q[1],1-(1-z['t'])*q[0])
    w=f[Y0:Y1,X0:X1].astype(np.float32); return np.clip((w-z['g'][...,None]*z['R'])/z['t'][...,None],0,255),z['hid'].astype(np.float32)
def tune():
    """in the frames before 148 the halo is weaker: find by how much, on the sky right of the glow, and how dark the box is, on the sky and the field beside its edges"""
    F=[f[Y0:Y1,X0:X1].astype(np.float32).copy() for i,f in rd(88,147,6,1920,1080)]; z=dict(np.load(D+'trk/ban4.npz')); y,x=np.mgrid[Y0:Y1,X0:X1]; A=[];B_=[]
    hal=(x>1035)&(x<1075)&(y>92)&(y<165); ref=(x>1092)&(x<1112)&(y>92)&(y<165)
    for f in F:
        s=np.median(f[ref],0)
        if f[ref].std(0).max()>9 or f[hal].min()<120: continue
        r=(f[hal]-z['g'][hal][:,None]*z['R'])/s; A.append(((1-r.mean(1))*(1-z['t'][hal])).sum()/((1-z['t'][hal])**2).sum())
    for f in F:
        for xs,xe in ((753,765),(1157,1168)):
            o=(xs-14,xs-6) if xs<900 else (xe+6,xe+14); i_=(x>=xs)&(x<xe)&(y>200)&(y<240); u=(x>=o[0])&(x<o[1])&(y>200)&(y<240); a=f[i_].reshape(40-1,-1,3).mean(1) if i_.sum()%39==0 else None; a=np.array([f[(y==yy)&i_].mean(0) for yy in range(201,240)]); b=np.array([f[(y==yy)&u].mean(0) for yy in range(201,240)]); B_+=list(np.concatenate([a.mean(1)[:,None],b.mean(1)[:,None]],1))
    B_=np.array(B_); k=np.median(B_[:,0]/np.maximum(B_[:,1],20)); tb=np.median(z['t'][(x>=753)&(x<1168)&(y>200)&(y<240)]); print('halo',np.round(A,2),'box at its ends lets through %.3f, map says %.3f'%(k,tb)); q=np.float32([np.median(A) if A else 1,k/tb]); np.save(D+'trk/ban4s.npy',q); print(q)
def run(K):
    F={}
    for i,f in rd(86,154,1,1920,1080): F[i]=f.copy()
    U={i:undo(f)[0] for i,f in F.items()}; hid=undo(F[86])[1]; g={i:cv2.GaussianBlur(cv2.cvtColor(u.astype(np.uint8),cv2.COLOR_BGR2GRAY),(0,0),1.6).astype(np.float32) for i,u in U.items()}; h,w=hid.shape; ok=((hid==0)*255).astype(np.uint8); ok[:66]=0          # the compass does not count
    for k in K:
        u=U[k].copy(); need=hid.copy(); acc=np.zeros_like(u); wt=np.zeros((h,w),np.float32); T0=np.eye(2,3,dtype=np.float32); L=[j for d in range(4,61,4) for j in (k-d,k+d) if 86<=j<=(147 if k<=147 else 153) and (j<=147)==(k<=147)]; prev={-1:T0,1:T0}
        log=[]
        for j in L:
            s=1 if j>k else -1; A=prev[s].copy()
            try: r,A=cv2.findTransformECC(g[k],g[j],A,cv2.MOTION_AFFINE,(3,60,1e-5),ok,3)
            except cv2.error: continue
            if len(K)<6: log.append((j,round(float(r),2),A[:,2].round(1).tolist()))
            if r<.55: continue
            prev[s]=A; v=cv2.warpAffine(U[j],A,(w,h),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP,borderMode=cv2.BORDER_REPLICATE); q=1-cv2.warpAffine(cv2.dilate(hid,np.ones((3,3),np.uint8)),A,(w,h),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP,borderValue=1); q=q*np.exp(-abs(j-k)/9.); acc+=v*q[...,None]; wt+=q
            if wt[hid>0].min()>.25 and abs(j-k)>12: break
        # letters: between the rows above and below them, as far as no neighbour shows the place itself
        H_=cv2.dilate(hid,np.ones((3,3),np.uint8)); st=np.zeros((h,w),np.float32); a0,a1,b0,b1=196-Y0,236-Y0,786-X0,1134-X0; st[a0:a1,b0:b1]=1; bl=u.copy(); up,dn=cv2.blur(u[a0-5:a0-1,b0:b1].mean(0)[None],(3,1)),cv2.blur(u[a1+1:a1+5,b0:b1].mean(0)[None],(3,1)); q=np.linspace(0,1,a1-a0)[:,None,None]; q=q*q*(3-2*q); bl[a0:a1,b0:b1]=up*(1-q)+dn*q; c=acc/np.maximum(wt,1e-4)[...,None]; tr=np.clip((wt-.12)/.25,0,1)[...,None]; lo=(wt<.10)&(H_>0)&(st==0); c=np.where(st[...,None]>0,bl*(1-tr)+c*tr,np.where((H_>0)[...,None],c,u)); e=cv2.GaussianBlur(np.maximum(H_*(1-st),st),(0,0),1.5)[...,None]
        if lo.any(): c=cv2.inpaint(np.clip(c,0,255).astype(np.uint8),lo.astype(np.uint8),5,cv2.INPAINT_TELEA).astype(np.float32)
        u=u*(1-e)+c*e; o=F[k].astype(np.float32).copy(); ew=np.ones((h,w),np.float32); ew[:66-0]=np.clip((np.arange(66)-34)/24,0,1)[:,None]; ew=ew[...,None]; o[Y0:Y1,X0:X1]=o[Y0:Y1,X0:X1]*(1-ew)+u*ew; cv2.imwrite(D+f'end/n/{k}.png',np.clip(o,0,255).astype(np.uint8)); print(k,'still hidden',int(lo.sum()),log[:30:3],flush=True)
if __name__=='__main__':
    if sys.argv[1]=='fit': fit(); tune()
    else: run([int(v) for v in sys.argv[2:]] if len(sys.argv)>3 else range(86,154))
