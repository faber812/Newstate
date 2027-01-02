"""The front wall as one flat clean picture from the 4K frames round 1002.  python wallmos.py -> cl/wallraw.npz (im,tot), tmp/wm.jpg"""
import sys,cv2,numpy as np; sys.path[:0]=['projects/edit04','.']
from wallfit import G,px,W,H,K0
from rect import B0
PPU=320; X0=-11.; Zt=G.ZT; w,h=int((G.TR-X0)*PPU),int((G.ZT-G.ZB)*PPU)
z_=np.load('projects/edit04/cl/tc_plain.npz'); T=cv2.resize(z_['T'].astype(np.float32),(W*2,H*2),interpolation=cv2.INTER_LINEAR); C=cv2.resize(z_['C'].astype(np.float32),(W*2,H*2),interpolation=cv2.INTER_LINEAR)
def clean(f): return np.clip((f.astype(np.float32)-C)/np.maximum(T,.3)[...,None],0,255).astype(np.uint8)
def bad(k):
    m=B0.copy(); m[425:520,120:580]=1; m[520:640,40:300]=1; m[70:262,735:1190]=1; m[640:760,706:1216]=1; m[410:670,850:1070]=1; m[540:1080,560:1040]=1; m[470:580,1040:1290]=1; m[640:770,150:260]=1
    if 990<k<1001: m[540:1080,330:900]=1
    if k<950: m[:]=np.where(B0>0,1,0); m[420:640,318:452]=1; m[540:640,40:220]=1; m[600:1080,560:1060]=1; m[70:262,735:1190]=1; m[330:490,860:1330]=1; m[380:640,1580:1800]=1; m[425:520,120:600]=0; m[0:60,1660:1740]=1
    if k>=1005: m[440:700,420:530]=1
    return cv2.dilate(m,np.ones((5,5),np.uint8))
def texel_to_1002():
    x=X0+(np.arange(w)+.5)/PPU; z=G.ZT-(np.arange(h)+.5)/PPU; X=np.stack(np.broadcast_arrays(x[None],np.zeros((h,w)),z[:,None]),-1).reshape(-1,3); q=px(X,G.cam); return q[:,:2].reshape(h,w,2).astype(np.float64),q[:,2].reshape(h,w)
if __name__=='__main__':
    KS=[1002,1000,998,996,1004,1006,1008,1010,1012,1014,1016,1018,1020,1022]; EA=[882,887,878,873,868,864,859,855,850,846,842,837]; KS+=EA; F={}
    for k in KS:
        r=cv2.imread(f'projects/edit04/tmp/live4k_{k}.png'); F[k]=clean(r)
        if k<950: F[k][860:1020,230:1210]=r[860:1020,230:1210]; F[k][1030:1290,60:620]=r[1030:1290,60:620]; B={k:bad(k) for k in KS}; si=cv2.SIFT_create(7000,contrastThreshold=.012); fe={}
    for k in KS:
        g=cv2.cvtColor(cv2.resize(F[k],(W,H),interpolation=cv2.INTER_AREA),cv2.COLOR_BGR2GRAY); g=cv2.createCLAHE(3.,(8,8)).apply(g); fe[k]=si.detectAndCompute(g,(1-B[k])*255)
    Hs={K0:np.eye(3)}; bf=cv2.BFMatcher(); wallbox=np.float32([(0,245),(1718,60),(1718,1080),(300,1020),(0,950)])
    for side in ([k for k in KS if k>K0],[1000,998,996],EA):
        p=K0
        for k in side:
            best=None
            for q in {K0,p}:
                mt=[a for a,b in bf.knnMatch(fe[k][1],fe[q][1],k=2) if a.distance<.78*b.distance]; A=np.float32([fe[k][0][a.queryIdx].pt for a in mt]); Q=np.float32([fe[q][0][a.trainIdx].pt for a in mt]); Qm=cv2.perspectiveTransform(Q[None],Hs[q])[0]; ok=np.array([(k<950 or cv2.pointPolygonTest(wallbox,(float(a),float(b)),False)>=0) and not(1030<a<1302 and 350<b<945) and not (a<262 and 405<b<770) for a,b in Qm])
                if ok.sum()<12: continue
                hh,i=cv2.findHomography(A[ok],Qm[ok],cv2.USAC_MAGSAC,1.6,maxIters=8000,confidence=.9995)
                if hh is not None and (best is None or i.sum()>best[1]): best=(hh,int(i.sum()),q,int(ok.sum()))
            if best is None: print(k,'no match'); continue
            Hs[k]=best[0]; print(k,'on',best[2],'inliers',best[1],'of',best[3]); p=k
    q0,dep=texel_to_1002(); S=[];Gw=[]
    for k in Hs:
        M=np.linalg.inv(Hs[k]); u=(q0@M[:2,:2].T+M[:2,2]); den=q0@M[2,:2]+M[2,2]; u=u/den[...,None]; a=(u[...,0]*2-.5).astype(np.float32); b=(u[...,1]*2-.5).astype(np.float32); ok=(dep>.2)&(den*np.sign(M[2,2])>0)&(a>6)&(a<2*W-7)&(b>6)&(b<2*H-7); hid=cv2.remap(B[k].astype(np.float32),(a/2-.25).astype(np.float32),(b/2-.25).astype(np.float32),cv2.INTER_LINEAR,borderValue=1); dx=np.abs(np.gradient(a,axis=1)); g=ok*(hid<.03)*np.minimum(dx,1.6)*(1. if k!=K0 else 1.6)*(np.exp(-abs(k-K0)/30.) if k>950 else .2)
        S.append(cv2.remap(F[k],a,b,cv2.INTER_AREA if False else cv2.INTER_LINEAR)); Gw.append(g.astype(np.float32))
    S=np.stack(S); Gw=np.stack(Gw); np.savez('projects/edit04/cl/wallH.npz',k=np.array(list(Hs)),H=np.stack([Hs[k] for k in Hs]))
    xs_=X0+(np.arange(w)+.5)/PPU; zs_=G.ZT-(np.arange(h)+.5)/PPU; win=((xs_>-9.35)&(xs_<-6.13))[None]&((zs_<.74)&(zs_>-1.42))[:,None]      # inside of the window: frames near 1010 only, it has depth
    for i,k in enumerate(Hs): Gw[i]=np.where(win,(Gw[i]>0)*{882:1.,887:.3,878:.15,873:.01,868:.005}.get(int(k),1e-5 if k<950 else 1e-7),Gw[i])
    dr=((xs_>-1.25)&(xs_<.05))[None]&((zs_<.72)&(zs_>-1.62))[:,None]
    for i,k in enumerate(Hs): Gw[i]=np.where(dr,(Gw[i]>0)*np.exp(-abs(k-1002)*1.2)+1e-9*(Gw[i]>0),Gw[i])
    tot=Gw.sum(0); out=np.zeros((h,w,3),np.uint8)
    for y in range(0,h,64):
        x=S[:,y:y+64]; g=Gw[:,y:y+64]; g=np.where(g>=.6*g.max(0,keepdims=True),g,0)*1e3+1e-30
        for c in range(3): o=np.argsort(x[...,c],0,kind='stable'); xs=np.take_along_axis(x[...,c],o,0); ws=np.cumsum(np.take_along_axis(g,o,0),0); j=(ws>=ws[-1:]*.5).argmax(0); out[y:y+64,...,c]=np.take_along_axis(xs,j[None],0)[0]
    np.savez('projects/edit04/cl/wallraw.npz',im=out,tot=(tot>1e-12).astype(np.uint8)); v=out.copy(); v[tot<=0]=(255,0,255); cv2.imwrite('projects/edit04/tmp/wm.jpg',cv2.resize(v,None,fx=.6,fy=.6,interpolation=cv2.INTER_AREA),[1,90]); print(out.shape,'seen %.2f'%(tot>0).mean())
