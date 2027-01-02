"""The crossroads frames 2636..2664 without the message: every real surface behind it comes from a frame where nothing covers it.
python near.py still  (makes 2654 first) | python near.py part parts   -> cl/strip/fffff.png (rows 330..446, columns 700..1200)"""
import sys,os,cv2,numpy as np; sys.path[:0]=['projects/edit04','.']
from sheet import rd
B0=(330,446,700,1200); G=lambda q,s: cv2.GaussianBlur(q.astype(np.float32),(0,0),s); HW=(1920,1080)
D=next(rd(2604,2605,1,1920,1080))[1].copy(); gd=G(cv2.cvtColor(D,cv2.COLOR_BGR2GRAY),.8); sf=cv2.SIFT_create(0,contrastThreshold=.004,edgeThreshold=25)
P={'second':[(843,391),(860,384),(1046,373),(1048,393),(1054,424),(934,404.5),(898,400)],'top':[(736,404),(842,392.5),(898,402),(934,408),(1054,427),(1240,458),(1240,503)],'front':[(722,405),(736,404),(1240,503),(1240,552),(719,430)]}
DARK=[(946,406.5),(1046,395),(1049,395),(1053,422)]
def poly(p): m=np.zeros((1080,1920),np.uint8); cv2.fillPoly(m,[np.int32(np.round(np.array(p)*8))],1,shift=3); return m
def feat(g,m): p,d=sf.detectAndCompute(np.clip(g,0,255).astype(np.uint8),m*255); return np.float32([q.pt for q in p]).reshape(-1,2),d
FD={n:feat(gd,poly(P[n])) for n in P}; OK=np.ones((1080,1920),np.uint8); OK[374:411,770:1145]=0; OK[350:360,700:1180]=0; OK[417:428,700:1180]=0; OK[560:]=0
def fit(n,gt,H,ok,rounds=(14,7,5)):
    m=poly(P[n]); pa,da=FD[n]; num=0
    for r in rounds:
        mt=cv2.dilate(cv2.warpPerspective(m,H,HW,flags=cv2.INTER_NEAREST),np.ones((9,9),np.uint8))&ok; pb,db=feat(gt,mt)
        if db is None: break
        pr=cv2.perspectiveTransform(pa[None],H)[0]; I=[];J=[]
        for i in range(len(pa)):
            c=np.where(np.abs(pb-pr[i]).max(1)<r)[0]
            if len(c)<1: continue
            e=np.linalg.norm(db[c]-da[i],axis=1); o=np.argsort(e)
            if len(c)==1 and e[0]<210 or len(c)>1 and e[o[0]]<.82*e[o[1]] and e[o[0]]<260: I.append(i);J.append(c[o[0]])
        if len(I)<(8 if n=='second' else 20): break
        if n=='second': A,q=cv2.estimateAffine2D(pa[I],pb[J],ransacReprojThreshold=1.6); H1=None if A is None else np.vstack([A,[0,0,1]])
        else: H1,q=cv2.findHomography(pa[I],pb[J],cv2.RANSAC,1.6)
        if H1 is None or q.sum()<(8 if n=='second' else 16): break
        H=H1; num=int(q.sum())
    return H,num
def put(out,src,H,m,soft=.7,dy=0.):
    M=np.array([[1,0,0],[0,1,dy],[0,0,1]],np.float64)@H; q=cv2.warpPerspective(src,M,HW,flags=cv2.INTER_CUBIC,borderMode=cv2.BORDER_REPLICATE).astype(np.float32); a=cv2.warpPerspective(G(m,soft),M,HW,flags=cv2.INTER_LINEAR); a=np.clip(a*1.6-.3,0,1)[...,None]; return out*(1-a)+q*a
def edges(im):
    """the plate's two thin edge lines"""
    for a,b in ((351,358),(417,425)): t=((np.arange(a+1,b)-a)/(b-a))[:,None,None]; im[a+1:b,740:1172]=im[a-1:a+1,740:1172].mean(0)[None]*(1-t)+im[b:b+2,740:1172].mean(0)[None]*t
    return im
def build(k,f,Hs,ground=None,Hg=None,Hp=None):
    un=cv2.imread(f'projects/edit04/cl/msg/{k:05d}.png'); T=f.copy().astype(np.float32); T[330:446,700:1200]=un; T=edges(T)
    if ground is None:
        # haze left on the road: its slow colour is taken from the road beside it
        q=T[354:424,1108:1176]; ref=G(f[354:424,1180:1250].astype(np.float32),8).mean(1,keepdims=True); low=np.stack([G(q[...,c],9) for c in range(3)],-1); w=np.clip((1176-np.arange(1108,1176))/14,0,1)*1.; T[354:424,1108:1176]=q+(ref-low)*w[None,:,None]
        # the pillar: dark, without colour spots
        q=T[374:412,740:884]; c=f[430:470,740:884].reshape(-1,3).mean(0); L=q.mean(-1,keepdims=True); base=f[424:432,700:760].reshape(-1,3).mean(0); near=np.minimum(L,base.mean()*1.25); z=poly([(700,350),(884,350),(884,374.5),(779,386.5),(762,390),(757,412),(740,420),(700,420)])[374:412,740:884]; z=G(z,1.2)[...,None]; T[374:412,740:884]=q*(1-z)+(near*base/base.mean())*z
    else:
        T=cv2.warpPerspective(ground,Hg,HW,flags=cv2.INTER_CUBIC,borderMode=cv2.BORDER_REPLICATE).astype(np.float32); T=put(T,ground,Hp,poly([(600,345),(884.5,338),(884.5,374.5),(779,386.5),(762,390),(757,413),(775,420),(775,470),(600,470)]),.8)
    flat=np.empty_like(D); flat[:]=(26,31,33); T=put(T,flat,Hs['second'],poly([(905,400),(1049,394),(1054,436),(960,424)]))
    for s in (22,15,8,3): T=put(T,D,Hs['second'],poly(DARK),.7,s)
    T=put(T,D,Hs['second'],cv2.dilate(poly(P['second']),np.ones((5,5),np.uint8))&poly([(848,360),(1052,366),(1060,424),(934,404.5),(898,400),(848,391)]))
    for n in ('top','front'): T=put(T,D,Hs[n],poly(P[n]))
    # the clean frame's light is matched to this frame's outside the box
    box=np.zeros((1080,1920),np.float32); box[351:426,735:1176]=1; box=G(box,2.)[...,None]; return f*(1-box)+T*box
if __name__=='__main__':
    os.makedirs('projects/edit04/cl/strip',exist_ok=True); z=np.load('projects/edit04/cl/strip_2654.npz'); H54={n:np.linalg.inv(z[n]) for n in ('second','top','front')}
    if sys.argv[1]=='still':
        f=next(rd(2654,2655,1,1920,1080))[1]; r=build(2654,f,H54); cv2.imwrite('projects/edit04/cl/ground_2654.png',np.clip(r,0,255).astype(np.uint8)); cv2.imwrite('projects/edit04/cl/strip/02654.png',np.clip(r[330:446,700:1200],0,255).astype(np.uint8)); raise SystemExit
    down=sys.argv[1]=='down'; K=list(range(2653,2635,-1)) if down else list(range(2655,2665)); A=cv2.imread('projects/edit04/cl/ground_2654.png'); ga=cv2.cvtColor(A,cv2.COLOR_BGR2GRAY); ms=np.zeros((1080,1920),np.uint8); ms[325:352,890:1330]=1; ms[352:470,1115:1262]=1; ms[345:560,420:672]=1; ms[300:352,930:1000]=0; s2=cv2.SIFT_create(0,contrastThreshold=.006,edgeThreshold=20); p1,d1=s2.detectAndCompute(ga,ms*255); p1=np.float32([q.pt for q in p1]); Hg=np.eye(3); near=np.eye(3)
    F={k:f.copy() for k,f in rd(min(K),max(K)+1,1,1920,1080)}
    for k in K:
        f=F[k]; gt=cv2.cvtColor(f,cv2.COLOR_BGR2GRAY); ok=OK.copy(); ok[350:428,700:1200]=0
        mt=cv2.dilate(cv2.warpPerspective(ms,Hg,HW,flags=cv2.INTER_NEAREST),np.ones((41,41),np.uint8)); mt[350:428,690:1185]=0; p2,d2=s2.detectAndCompute(gt,mt*255); p2=np.float32([q.pt for q in p2]); pr=cv2.perspectiveTransform(p1[None],Hg)[0]; I=[];J=[]
        for i in range(len(p1)):
            c=np.where(np.abs(p2-pr[i]).max(1)<26)[0]
            if len(c)<2: continue
            e=np.linalg.norm(d2[c]-d1[i],axis=1); o=np.argsort(e)
            if e[o[0]]<.8*e[o[1]] and e[o[0]]<280: I.append(i);J.append(c[o[0]])
        ng=0
        if len(I)>=12:
            H1,q=cv2.findHomography(p1[I],p2[J],cv2.RANSAC,2.)
            if H1 is not None and q.sum()>=12: Hg=H1; ng=int(q.sum())
        g=G(gt,.8); Hf,nf=fit('front',g,near@H54['front'],ok,(26,12,6,5))
        if nf: near=Hf@np.linalg.inv(H54['front']); near/=near[2,2]
        Ht,nt=fit('top',g,near@H54['top'],ok,(12,6,5)); Hs={'front':Hf,'top':Ht}; mid=.5*(near+Hg/Hg[2,2])@H54['second']; n2=0; Hs['second']=mid
        if k>=2646:
            T=f.copy(); T[330:446,700:1200]=cv2.imread(f'projects/edit04/cl/msg/{k:05d}.png'); H2,n2=fit('second',G(cv2.cvtColor(T,cv2.COLOR_BGR2GRAY),.8),mid,OK,(9,6,4)); Hs['second']=H2
        r=build(k,f,Hs,A,Hg,near); cv2.imwrite(f'projects/edit04/cl/strip/{k:05d}.png',np.clip(r[330:446,700:1200],0,255).astype(np.uint8)); c=lambda H: np.round(cv2.perspectiveTransform(np.float32([[(900,380)]]),H)[0][0]-(900,380),1).tolist(); print(k,'ground',ng,c(Hg),'front',nf,c(near),'top',nt,'second',n2,flush=True)
