"""What lies under the interface, taken from the neighbouring frames of the recording: the camera turns, the buttons stay, so every place is free of them at some moment.
fill(k, K, s, op, cuts) -> (picture, holes left).   python plate.py door|window|exit|bridge|wreck a:b:s   -> tmp/pl_<name>.jpg"""
import sys,cv2,numpy as np; sys.path[:0]=['projects/bad05','projects/edit04','.']
from foot import scene,frame,T,FEED,CAP
from sheet import rd
W,H=1920,1080; P='/home/user/Newstate/projects/bad05/'
def sift(g,m): q=cv2.SIFT_create(6000,contrastThreshold=.012); return q.detectAndCompute(g,m)
def gray(s): return cv2.cvtColor(np.clip(s,0,255).astype(np.uint8),cv2.COLOR_BGR2GRAY)
def fill(k,K,s,op,cuts=(),body=None,soft=True,verbose=True,take=5,only=None,where=None,never=()):
    """s, op: cleaned frame k and its holes; cuts: boxes of texts that stand in all those frames; body: polygon of what moves with the camera (never matched)"""
    hole=op>0; cl=cv2.createCLAHE(3,(8,8)); bm=np.ones((H,W),np.uint8)*255
    if body is not None: cv2.fillPoly(bm,[np.int32(body)],0)
    tv=cv2.erode((T>.985).astype(np.uint8),np.ones((7,7),np.uint8))      # no button over it at all
    v0=(cv2.erode((~hole).astype(np.uint8),np.ones((9,9),np.uint8))&tv)*255&bm; ka,da=sift(cl.apply(gray(s)),v0); L=[]; fl=cv2.BFMatcher(cv2.NORM_L2)
    want=(hole|((T<.985) if soft else False))&(bm>0)
    for x0,y0,x1,y1 in never: want[y0:y1,x0:x1]=False
    if where is not None: want&=cv2.fillPoly(np.zeros((H,W),np.uint8),[np.int32(where)],1)>0
    if only is not None: q=np.zeros((H,W),np.uint8); cv2.fillPoly(q,[np.int32(only)],255); want&=q>0; v0&=q; ka,da=sift(cl.apply(gray(s)),v0)
    for q,f in rd(min(K),max(K)+1,1,W,H):
        if q not in K or q==k: continue
        t,o=scene(q,f,cap=True,extra=list(cuts)); v=(cv2.erode((o==0).astype(np.uint8),np.ones((11,11),np.uint8))&tv)&(bm>0).astype(np.uint8); kb,db=sift(cl.apply(gray(t)),v*255 if only is None else v*255&cv2.dilate(cv2.fillPoly(np.zeros((H,W),np.uint8),[np.int32(only)],255),np.ones((61,61),np.uint8)))
        if db is None or len(kb)<30: continue
        m=[a for a,b in fl.knnMatch(db,da,k=2) if a.distance<.78*b.distance]
        if len(m)<14: continue
        A=np.float32([kb[a.queryIdx].pt for a in m]); B=np.float32([ka[a.trainIdx].pt for a in m]); M,ok=cv2.findHomography(A,B,cv2.USAC_MAGSAC,2.,maxIters=8000,confidence=.9999)
        if M is None or ok.sum()<14: continue
        e=np.linalg.norm(cv2.perspectiveTransform(A[:,None],M)[:,0]-B,axis=1)[ok.ravel()>0]; L.append((abs(q-k),q,M,t,v,int(ok.sum()),float(np.median(e))))
    L.sort(key=lambda a:a[0]); n=np.zeros((H,W),np.uint8); buf=np.zeros((take,H,W,3),np.float32); val=np.zeros((take,H,W),bool)
    for _,q,M,t,v,c,e in L:
        need=want&(n<take)
        if not need.any(): break
        g=cv2.warpPerspective(t.astype(np.float32),M,(W,H),flags=cv2.INTER_CUBIC); u=cv2.warpPerspective(v*255,M,(W,H),flags=cv2.INTER_LINEAR)>250; u&=need; yy,xx=np.nonzero(u); i=n[yy,xx]; buf[i,yy,xx]=g[yy,xx]; val[i,yy,xx]=True; n[yy,xx]+=1
    w=np.where(val[...,None],buf,np.nan); import warnings; warnings.simplefilter('ignore'); med=np.nanmedian(w,0); have=(n>0)&want; r=s.copy(); a=cv2.GaussianBlur(have.astype(np.float32),(0,0),1.)*have; a=np.where(hole,have,a)[...,None]; r=np.where(have[...,None],np.nan_to_num(med)*a+s*(1-a),r)
    if verbose: print(k,'frames',len(L),[(q,c,round(e,2)) for _,q,M,t,v,c,e in L[:4]],'holes %.3f -> %.3f'%(hole.mean(),(hole&~have).mean()),flush=True)
    return r.astype(np.float32),(hole&~have).astype(np.uint8)
X0=[(948,468,974,612),(872,530,1048,552),(513,803,622,907),(1298,924,1500,1032),(156,655,256,755),(458,938,542,1022)]
# K: frames to look at; body: the man and what he carries or drives; cut: texts and marks that stand there in those frames; planes: parts of the picture that move on their own
Q={'door':dict(K=(2588,2633,2),body=[(560,1080),(520,760),(640,690),(760,690),(900,720),(1000,760),(1010,1080)],cut=[(1060,250,1330,640),(858,458,1034,662),(1172,586,1484,652),(752,500,872,640)],cap=(640,655,1280,752),extra=(2572,2588,2),where=[(840,440),(1052,440),(1052,690),(740,690),(740,500)],feed=[(136,446,702,504),(56,528,424,584),(136,608,520,656)],never=[(1000,0,1310,92)],skip=[(690,-40),(1004,-40),(1012,474),(752,486)],letters=True),
 'window':dict(K=(4261,4293,2),body=[(590,820),(600,560),(660,530),(740,560),(800,590),(1000,570),(1190,580),(1190,1080),(600,1080)],cut=[(560,735,1340,880),(900,740,1160,1000),(1590,840,1780,1060),(1180,480,1430,660),(1030,500,1160,660),(1130,310,1262,452),(1388,412,1462,492),(1510,490,1616,604),(1224,988,1300,1056),(576,478,734,510),(630,508,716,552)],cap=None,feed=[(136,446,694,506),(52,526,694,586),(52,580,330,654)],never=[(52,440,480,660)],first=[(40,440,760,510),(40,520,760,588)],letters=True),
 'exit':dict(K=(4751,4781,2),body=[(590,1080),(620,900),(640,690),(720,640),(800,560),(900,560),(960,660),(1010,800),(1030,1080)],cut=[(1250,0,1400,46),(360,455,470,700),(1270,1020,1360,1076),(1410,920,1500,1030)],cap=(636,650,1304,754),feed=[(136,446,546,504),(52,526,566,586),(52,584,310,614),(52,608,596,668)],never=[(1196,0,1420,150)],skip=[(1075,-40),(1196,-40),(1166,334),(1076,346)],letters=True),
 'bridge':dict(K=(3763,3829,2),body=[(600,1080),(620,830),(700,640),(760,560),(880,540),(960,600),(1010,760),(1060,900),(1060,1080)],cut=[(1384,408,1470,498),(1500,390,1590,480),(820,770,1160,870),(1030,532,1070,562),(850,532,890,562),(1224,980,1310,1056),(1620,380,1652,420)],cap=(720,755,1190,885),feed=[(136,446,694,506),(52,526,330,576)],never=[(120,440,700,510),(120,0,470,70)],sky=[(120,0,470,70)],letters=True,planes=[[(0,470),(700,300),(960,290),(1180,420),(1700,790),(1920,900),(1920,1080),(0,1080)]]),
 'wreck':dict(K=(2333,2361,2),body=None,cut=[(925,435,1005,505),(880,520,1030,560),(385,430,490,660),(925,505,995,575),(1160,590,1440,645)],cap=None,feed=[(52,530,330,580)])}
def plate(n):
    """clean picture of a flight's frame, what is still a hole"""
    import dive; j=dive.J[n]; q=Q[n]; cuts=X0+q['cut']+([q['cap']] if q['cap'] else []); s,op=scene(j['k'],feed=False,cap=False,extra=cuts+q['feed']); body=q['body']
    for pl in q.get('planes',[])+[None]:
        s,op=fill(j['k'],list(range(*q['K'])),s,op,cuts,body,only=pl,never=q.get('never',()))
        if 'extra' in q and op.any(): s,op=fill(j['k'],list(range(*q['extra'])),s,op,cuts,body,only=pl,soft=False,where=q.get('where'),never=q.get('never',()))
    return s,op
def pfill(img,bad,foreign,rad=110,pad=70):
    """patch search that never takes from foreign places"""
    from pm import one; o=img.astype(np.float32).copy(); hh,ww=bad.shape; g=cv2.dilate(bad,np.ones((11,11),np.uint8)); n,lab,st,_=cv2.connectedComponentsWithStats(g)
    for i in range(1,n):
        x,y,w,h,_=st[i]; p=pad+min(w,h)//2; x0,y0,x1,y1=max(0,x-p),max(0,y-p),min(ww,x+w+p),min(hh,y+h+p); q=slice(y0,y1),slice(x0,x1); M=bad[q].astype(np.uint8); mine=(lab[q]==i)&(M>0); o[q]=np.where(mine[...,None],one(o[q],M,rad,3,foreign[q]),o[q])
    return o
def body_fill(n,s,b,j):
    """the man under the interface: letters, map and icons filled from himself, the faint dark boxes stay on him"""
    import capm; f=frame(j['k']); m=np.zeros((H,W),np.uint8); m[822:1050,729:882]=1; m[1000:1074,120:1234]=1; m[822:932,926:1174]=0
    for x0,y0,x1,y1 in ((626,930,686,1072),(513,803,622,907),(458,938,542,1022),(1174,920,1236,1014)): m[y0:y1,x0:x1]=1
    for x0,y0,x1,y1 in Q[n]['cut']:
        if (x1-x0)<200 and y1-y0<180 and not (x0<900<x1 and y0>700): m[y0:y1,x0:x1]=1
    t=f.copy(); c=Q[n]['cap'] or (560,735,1340,880); q=f[c[1]:c[3],c[0]:c[2]]; L=((q.max(-1)-cv2.medianBlur(np.clip(q,0,255).astype(np.uint8),25).max(-1))>20).astype(np.uint8); L=cv2.dilate(L,np.ones((7,7),np.uint8)); m[c[1]:c[3],c[0]:c[2]]|=L
    if n=='window': m[780:860,848:1072]=1
    m&=b; h=cv2.resize(t,(960,540),interpolation=cv2.INTER_AREA); hm=(cv2.resize(m*255,(960,540),interpolation=cv2.INTER_AREA)>0).astype(np.uint8); hb=(cv2.resize(b,(960,540),interpolation=cv2.INTER_NEAREST)==0).astype(np.uint8); r=pfill(h,hm,hb,90,50); R=cv2.resize(r,(W,H),interpolation=cv2.INTER_CUBIC); e=cv2.GaussianBlur(cv2.dilate(m,np.ones((3,3),np.uint8)).astype(np.float32),(0,0),1.2)[...,None]; t=t*(1-e)+R*e; a=cv2.GaussianBlur(cv2.erode(b,np.ones((7,7),np.uint8)).astype(np.float32),(0,0),2)[...,None]; return s*(1-a)+t*a
def finish(n):
    """-> pl/dv_<n>.png and .npy (inverse depth)"""
    import dep,dive; from pm import smooth
    s,left=plate(n); q=Q[n]; b=np.zeros((H,W),np.uint8); sk=b.copy()
    if q['body'] is not None: cv2.fillPoly(b,[np.int32(q['body'])],1)
    if 'skip' in q: cv2.fillPoly(sk,[np.int32(q['skip'])],1)
    left=cv2.dilate(left,np.ones((5,5),np.uint8)); m=((left>0)&(b==0)&(sk==0)).astype(np.uint8)
    for x0,y0,x1,y1 in q.get('sky',[]): z=np.zeros((H,W),np.uint8); z[y0:y1,x0:x1]=1; w=smooth(s,((left>0)|(z>0)).astype(np.uint8)); s=np.where(z[...,None]>0,w,s); m[y0:y1,x0:x1]=0
    F=((b>0)|(sk>0)).astype(np.uint8)
    for x0,y0,x1,y1 in q.get('first',[])+[(0,0,W,H)]:
        z=np.zeros((H,W),np.uint8); z[y0:y1,x0:x1]=m[y0:y1,x0:x1]
        if not z.any(): continue
        rest=(m>0)&(z==0); h=cv2.resize(s.astype(np.float32),(960,540),interpolation=cv2.INTER_AREA); hm=(cv2.resize(z*255,(960,540),interpolation=cv2.INTER_AREA)>0).astype(np.uint8); hf=(cv2.resize(((F>0)|rest).astype(np.uint8)*255,(960,540),interpolation=cv2.INTER_AREA)>0).astype(np.uint8); hf[hm>0]=0; r=pfill(h,hm,hf); R=cv2.resize(r,(W,H),interpolation=cv2.INTER_CUBIC); e=cv2.GaussianBlur(z.astype(np.float32),(0,0),1.5)[...,None]; s=s*(1-e)+R*e; m=(rest).astype(np.uint8)
    if b.any(): s=body_fill(n,s,b,dive.J[n])
    o=np.clip(s,0,255).astype(np.uint8); cv2.imwrite(P+f'pl/dv_{n}.png',o)
    d,_=dep.fine(o[...,::-1].copy(),518,(2,3),2); d=cv2.resize(d,(960,540),interpolation=cv2.INTER_CUBIC); np.save(P+f'pl/dv_{n}.npy',d.astype(np.float32)); c=cv2.applyColorMap((np.clip(d/np.percentile(d,99.5),0,1)**.6*255).astype(np.uint8),cv2.COLORMAP_TURBO); cv2.imwrite(P+f'tmp/pl_{n}.jpg',np.vstack([cv2.resize(o,(1280,720),interpolation=cv2.INTER_AREA),cv2.resize(c,(1280,720))]),[1,90]); print('PLATE',n,flush=True)
if __name__=='__main__':
    for n in sys.argv[1:]: finish(n)
