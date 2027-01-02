"""The wall behind the message in the frozen crossroads picture: five real surfaces taken from frame 2604, where nothing covers them, each laid on by its own homography.
python strip54.py  -> cl/strip_2654.png (whole frame size, only rows 340-440 count) and tmp/s54.jpg"""
import sys,cv2,numpy as np; sys.path[:0]=['projects/edit04','.']
from sheet import rd
D=next(rd(2604,2605,1,1920,1080))[1].copy(); T=next(rd(2654,2655,1,1920,1080))[1].copy(); T[330:446,700:1200]=cv2.imread('projects/edit04/cl/msg/02654.png'); gd,gt=[cv2.GaussianBlur(cv2.cvtColor(q,cv2.COLOR_BGR2GRAY).astype(np.float32),(0,0),.8) for q in (D,T)]
# what may be compared in the target: no letters, not the man or his gun
ok=np.ones((1080,1920),np.uint8); ok[374:411,770:1145]=0; ok[352:358,700:1180]=0; ok[419:426,700:1180]=0; ok[560:]=0
P={'road':[(560,300),(1290,300),(1290,470),(1060,440),(1040,368),(842,395),(842,300)],
   'second':[(843,391),(860,384),(1046,373),(1048,393),(1054,428),(925,409),(898,402)],
   'top':[(736,404),(842,392.5),(898,402),(934,408),(1054,427),(1240,458),(1240,503),(736,404)],
   'front':[(722,405),(736,404),(1240,503),(1240,552),(719,430)],
   'pillar':[(632,341),(694,335),(842,341),(848,344),(848,359),(842,360),(842,393),(736,404),(722,405),(719,431),(735,440),(735,560),(655,560),(655,500),(643,470),(640,360),(633,356)]}
H0=cv2.getPerspectiveTransform(np.float32([(633,341),(841,342),(842,393),(693,352)]),np.float32([(678.6,320),(884.5,324.5),(884,374.5),(730,335)])); sh=np.array([[1,0,52],[0,1,-20],[0,0,1]],np.float64)
def ecc(name,init,model):
    m=np.zeros((1080,1920),np.uint8); cv2.fillPoly(m,[np.int32(np.round(np.array(P[name])*8))],1,shift=3); mt=cv2.warpPerspective(m,init,(1920,1080),flags=cv2.INTER_NEAREST); mt=cv2.dilate(mt,np.ones((7,7),np.uint8))&ok
    if name=='road': mt[:, :900]=0
    W=np.linalg.inv(init); W=(W/W[2,2]).astype(np.float32); best=None
    for it,(mm,g) in enumerate(((cv2.MOTION_AFFINE,7),(model,5),(model,3))):
        w=W[:2].copy() if mm==cv2.MOTION_AFFINE else W.copy()
        if mm==cv2.MOTION_AFFINE and it==0 and abs(W[2,:2]).max()>1e-7: continue
        try: c,w=cv2.findTransformECC(gt,gd,w,mm,(3,200,1e-6),mt*255,g); W=np.vstack([w,[0,0,1]]).astype(np.float32) if w.shape[0]==2 else w; best=c
        except cv2.error as e: print(name,'ecc',e.err if hasattr(e,'err') else e); break
    print(name,'match',best,np.linalg.inv(W/W[2,2]).round(4).tolist()); return W,m
# starts from points seen in both pictures, then matched features, then the fine fit
PT={'front':[((719,431),(757,412.4)),((724,405),(762,390)),((789,433.8),(819,421)),((824,441.4),(850,429.7)),((830.3,456.9),(855.9,446.9)),((882,451.7),(900.7,441.7)),((883.4,470.7),(903.4,462.4))],
    'top':[((736,404),(779,386.5)),((842,392.5),(884,374.5)),((1096.5,468),(1086,469)),((724,405),(762,390))],
    'pillar':[((633,341),(678.6,320)),((841,342),(884.5,324.5)),((842,393),(884,374.5)),((693,352),(730,335))],'second':[((1046,373),(1099,353)),((842,393),(884,374.5)),((1048,386),(1100,366))],'road':[((1046,373),(1099,353)),((848,359),(890,341))]}
sf=cv2.SIFT_create(0,contrastThreshold=.004,edgeThreshold=25)
def feat(g,m): p,d=sf.detectAndCompute(np.clip(g,0,255).astype(np.uint8),m*255); return np.float32([q.pt for q in p]),d
def fit(n):
    m=np.zeros((1080,1920),np.uint8); cv2.fillPoly(m,[np.int32(np.round(np.array(P[n])*8))],1,shift=3); a=np.float32([q[0] for q in PT[n]]); b=np.float32([q[1] for q in PT[n]])
    if n=='top': H,_=cv2.findHomography(a,b,0)
    elif len(a)>=4: H,_=cv2.findHomography(a,b,0) if n=='pillar' else (np.vstack([cv2.estimateAffine2D(a,b,method=cv2.LMEDS)[0],[0,0,1]]),0)
    elif len(a)>=3: H=np.vstack([cv2.estimateAffine2D(a,b,method=cv2.LMEDS)[0],[0,0,1]])
    else: H=np.array([[1,0,(b-a).mean(0)[0]],[0,1,(b-a).mean(0)[1]],[0,0,1]])
    for r in (22,10,6):
        mt=cv2.dilate(cv2.warpPerspective(m,H,(1920,1080),flags=cv2.INTER_NEAREST),np.ones((9,9),np.uint8))&ok
        if n=='road': mt[:, :895]=0
        pa,da=feat(gd,m); pb,db=feat(gt,mt); pr=cv2.perspectiveTransform(pa[None],H)[0]; I=[];J=[]
        for i in range(len(pa)):
            c=np.where(np.abs(pb-pr[i]).max(1)<r)[0]
            if len(c)<1: continue
            e=np.linalg.norm(db[c]-da[i],axis=1); o=np.argsort(e)
            if len(c)==1 and e[0]<210 or len(c)>1 and e[o[0]]<.82*e[o[1]] and e[o[0]]<260: I.append(i);J.append(c[o[0]])
        if len(I)<8: print(n,'few',len(I)); break
        if n in('second','road') or len(I)<25: A,q=cv2.estimateAffine2D(pa[I],pb[J],ransacReprojThreshold=1.6); H1=None if A is None else np.vstack([A,[0,0,1]])
        else: H1,q=cv2.findHomography(pa[I],pb[J],cv2.RANSAC,1.6)
        if H1 is None or q.sum()<7: print(n,'no fit'); break
        H=H1; print(n,'features',len(I),'agree',int(q.sum()),end=' | ')
    print(n,'points land at',np.round(cv2.perspectiveTransform(a[None],H)[0]-b,1).tolist()); return np.linalg.inv(H).astype(np.float64),m
out=T.astype(np.float32).copy(); R={'front':fit('front')}; F=np.linalg.inv(R['front'][0]); F/=F[2,2]
for x,y in ((800,416.5),(900,436.5),(1000,456),(1100,475.5),(1200,495)): q=cv2.perspectiveTransform(np.float32([[(x,y)]]),F)[0][0]; PT['top'].append(((x,y),(float(q[0]),float(q[1]))))
PT['top']=[q for q in PT['top'] if q[0]!=(736,404)]; R['top']=fit('top'); R['second']=fit('second'); NS=('second','top','front')
for n in NS:
    W,m=R[n]; q=cv2.warpPerspective(D,W,(1920,1080),flags=cv2.INTER_CUBIC|cv2.WARP_INVERSE_MAP).astype(np.float32); a=cv2.warpPerspective((cv2.GaussianBlur(m.astype(np.float32),(0,0),.7)*255).astype(np.uint8),W,(1920,1080),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP).astype(np.float32)/255; a=np.clip(a*1.6-.3,0,1)[...,None]
    o=out if n!='road' else out; out=o*(1-a)+q*a
box=np.zeros((1080,1920),np.float32); box[352:426,730:1172]=1; box=cv2.GaussianBlur(box,(0,0),2.)[...,None]; res=T*(1-box)+out*box; cv2.imwrite('projects/edit04/cl/strip_2654.png',np.clip(res,0,255).astype(np.uint8)); np.savez('projects/edit04/cl/strip_2654.npz',**{n:R[n][0] for n in R})
q=slice(290,480),slice(640,1260); cv2.imwrite('projects/edit04/tmp/s54.jpg',cv2.resize(np.vstack([T[q],np.clip(res,0,255).astype(np.uint8)[q],np.clip(out,0,255).astype(np.uint8)[q]]),None,fx=2.4,fy=2.4,interpolation=cv2.INTER_CUBIC),[1,90])
