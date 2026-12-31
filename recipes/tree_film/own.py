"""Outline of the creator's own figure (or his weapon at the eye) on every source frame -> tmp/own/NNNNN.png, half size.
Hand-given prompts on a few frames; from there the outline is carried on: moved along the flow it gives the prompts of the next frame.
python own.py k8 [sheet.jpg]"""
import sys,os,cv2,numpy as np; sys.path[:0]=['projects/ny27','.','projects/film02']; from sam import embed,decode
T='projects/ny27/tmp/'; W,H=1920,1080
# kill: left edge of the square crop, first and last source frame, prompts {frame: (box, points in, points out)}
J=dict(
 k2=(240,714,781,{716:((715,650,1240,1079),[(960,740),(960,950),(1160,960)],[(600,800),(1330,900)]),739:((300,600,800,1079),[(638,700),(461,960),(640,900)],[(1000,900)]),743:((530,570,910,1079),[(807,644),(643,858),(832,757)],[(450,900),(1050,900)]),747:((640,540,960,1079),[(839,611),(739,838),(925,840)],[(560,900),(1100,900)]),752:((650,520,980,1079),[(870,600),(760,880),(890,860)],[(560,900),(1100,900)]),764:((560,580,980,1079),[(930,640),(820,800),(960,900)],[(620,760),(1100,900)]),778:((690,480,1010,1079),[(870,620),(800,820),(940,820)],[(600,900),(1100,900)])}),
 k5=(420,1894,1957,{1894:((430,830,960,1079),[(720,1000),(905,940),(490,930)],[(1050,900),(640,780)]),1895:((440,730,980,1079),[(890,800),(650,850),(900,960),(560,1030)],[(1080,850),(560,760)]),1896:((530,700,990,1079),[(890,800),(725,780),(930,900),(620,1000)],[(1080,850),(560,780)]),1897:((560,700,1000,1079),[(900,790),(780,760),(960,900),(680,960)],[(1100,850),(600,750)]),1899:((640,620,1010,1079),[(940,650),(915,740),(950,900),(700,920)],[(1100,850),(600,780)]),1902:((660,590,1010,1079),[(950,640),(930,740),(960,900),(720,900)],[(1100,850),(600,780)]),1912:((670,570,1010,1079),[(890,650),(880,820),(960,900)],[(1100,900),(600,700)]),1930:((670,570,1010,1079),[(890,640),(880,830),(960,900)],[(1100,900),(600,700)]),1950:((670,570,1010,1079),[(900,640),(890,830),(970,900)],[(1100,900),(600,700)])}),
 k6=(420,2170,2225,{2171:[((690,600,1035,840),[(865,700),(960,760)],[(1130,700),(600,640)]),((480,690,1070,1079),[(640,980),(700,860),(955,1045)],[(1200,950),(560,620),(1150,1040)])],2175:[((690,600,1035,840),[(865,700),(960,760)],[(1130,700),(600,640)]),((480,690,1070,1079),[(640,980),(700,860),(955,1045)],[(1200,950),(560,620),(1150,1040)])],2179:[((690,600,1035,840),[(865,700),(960,760)],[(1130,700),(600,640)]),((480,690,1070,1079),[(640,980),(700,860),(955,1045)],[(1200,950),(560,620),(1150,1040)])],2184:[((690,600,1035,840),[(865,700),(960,760)],[(1130,700),(600,640)]),((480,690,1070,1079),[(640,980),(700,860),(955,1045)],[(1200,950),(560,620),(1150,1040)])],2189:[((690,600,1035,840),[(865,700),(960,760)],[(1130,700),(600,640)]),((480,690,1070,1079),[(640,980),(700,860),(955,1045)],[(1200,950),(560,620),(1150,1040)])],2193:[((690,600,1035,840),[(865,700),(960,760)],[(1130,700),(600,640)]),((480,690,1070,1079),[(640,980),(700,860),(955,1045)],[(1200,950),(560,620),(1150,1040)])],2197:((480,760,920,1079),[(715,925),(830,1040),(625,880)],[(1100,900),(560,700)]),2203:((620,690,1010,1079),[(938,798),(875,987),(824,785)],[(1150,900),(560,900)]),2208:((480,680,1090,1079),[(1010,820),(860,960)],[(1250,900),(620,850)]),2222:((580,640,1480,1079),[(1100,900),(1250,950),(690,980)],[(520,800),(1420,1000)])}),
 k7=(420,2466,2598,{2470:((690,690,1250,1079),[(960,820),(960,1020),(1190,880)],[(600,900),(1330,900)]),2530:((690,690,1250,1079),[(960,820),(960,1020),(1190,880)],[(600,900),(1330,900)]),2554:((520,560,960,1079),[(780,680),(700,900)],[(1100,900),(520,700)]),2562:((640,570,1070,1079),[(860,680),(800,860),(1000,940)],[(1150,900),(600,800)]),2592:((680,540,1080,1079),[(850,660),(830,860),(990,830)],[(1200,900),(600,900)])}),
 k8=(420,3405,3519,{3408:((690,580,1020,1079),[(860,690),(840,850),(970,900)],[(1150,900),(620,900)]),3440:((690,550,1010,1079),[(850,640),(830,840),(950,870)],[(1150,900),(620,900)]),3470:((660,520,1180,1079),[(890,610),(880,840),(1080,720)],[(1250,900),(600,900)]),3495:((660,480,1060,1079),[(840,640),(830,830),(950,680)],[(1150,900),(600,900)]),3514:((600,720,1080,1079),[(815,775),(810,900),(680,900),(960,880)],[(1200,900),(560,960)])}))
CUT=dict(k2=(739,),k6=(2196,),k7=(2549,)); FLOW=dict(k6=(2170,2195))               # first frame of a new view; stretch where the flow alone carries the outline
def grey(k): return cv2.resize(cv2.imread(f'{T}clean/{k:05d}.png',0),(960,540),interpolation=cv2.INTER_AREA)
D=cv2.DISOpticalFlow_create(1); yy,xx=np.mgrid[0:540,0:960].astype(np.float32)
def carry(M,a,b):
    """mask M of picture a on picture b"""
    f=D.calc(b,a,None); return cv2.remap(M,xx+f[...,0],yy+f[...,1],cv2.INTER_LINEAR)
def inner(M,n=4):
    m=(M>.6).astype(np.uint8); P=[]
    for _ in range(n):
        d=cv2.distanceTransform(m,cv2.DIST_L2,5); y,x=np.unravel_index(d.argmax(),d.shape)
        if d[y,x]<5: break
        P.append((float(x*2),float(y*2))); cv2.circle(m,(int(x),int(y)),int(d[y,x]*1.7)+4,0,-1)
    return P
def step(k,X,pr,ref,th=2):
    """one frame: several prompts vote, ref = outline expected there (or None)"""
    f=cv2.imread(f'{T}clean/{k:05d}.png')[...,::-1][:,X:X+1080]; e=embed(np.ascontiguousarray(f),th); V=np.zeros((1080,1080),np.float32); q=0.; S=[]
    if pr is not None: (x0,y0,x1,y1),IN,OUT=pr; bx=[(x0-X,y0,2),(x1-X,y1,3)]; a=[(x-X,y,1) for x,y in IN]; o=[(x-X,y,0) for x,y in OUT]; S+=[bx+a,bx+a+o,a+o]
    if ref is not None:
        ys,xs=np.where(ref>.5)
        if len(ys)>400: x0,x1,y0,y1=xs.min()*2-8,xs.max()*2+8,ys.min()*2-8,min(ys.max()*2+8,1079); bx=[(x0-X,y0,2),(x1-X,y1,3)]; a=[(x-X,y,1) for x,y in inner(ref)]; S+=[bx+a,bx+a[:2],a]
    R=cv2.resize(ref,(W,H))[:,X:X+1080] if ref is not None else None
    for pts in S:
        m,sc=decode(e,None,pts,(1080,1080))
        for j in range(len(sc)):
            L=cv2.resize(m[j],(1080,1080)); g=L>0; A=float(g.sum())
            if A<6000 or A>560000: continue
            if R is not None: i=float(np.minimum(g,R).sum()/np.maximum(g,R).sum()); w=float(sc[j])*max(i-.45,0)**2
            else: (x0,y0,x1,y1)=pr[0]; b=np.zeros_like(g); b[max(y0-12,0):y1+12,max(x0-X-12,0):x1-X+12]=1; r=float((g&b).sum())/A; hit=np.mean([g[int(min(y,1079)),int(np.clip(x-X,0,1079))] for x,y in pr[1]]); w=float(sc[j])**2*max(r-.8,0)*hit**2
            V+=w*(1/(1+np.exp(-np.clip(L*1.5,-20,20)))); q+=w
    if q<1e-6: return ref,0.
    M=np.zeros((H,W),np.float32); M[:,X:X+1080]=V/q; M=cv2.resize(M,(960,540),interpolation=cv2.INTER_AREA)
    if ref is not None: M=.75*M+.25*ref
    return M,q
if __name__=='__main__':
    import time; k_=sys.argv[1]; X,a,b,PR=J[k_]; ks=sorted(PR)
    have=lambda k:os.path.exists(f'{T}clean/{k:05d}.png')
    while not have(a): a+=1
    while not have(b): b-=1
    T0=time.time(); R={}
    def put(k,m): R[k]=m; cv2.imwrite(f'{T}own/{k:05d}.png',(np.clip(m,0,1)*255).astype(np.uint8)); return m
    def put(k,m): R[k]=m; cv2.imwrite(f'{T}own/{k:05d}.png',(np.clip(m,0,1)*255).astype(np.uint8)); return m
    for i,s in enumerate(ks):                                    # from every hand-made frame half the way to its neighbours
        lo=a if i==0 else (ks[i-1]+s)//2+1; hi=b if i==len(ks)-1 else (s+ks[i+1])//2; cu=CUT.get(k_,()); lo=max([lo]+[c for c in cu if c<=s]); hi=min([hi]+[c-1 for c in cu if c>s])
        if i and any(ks[i-1]<c<=s for c in cu): lo=max(c for c in cu if c<=s)
        if i<len(ks)-1 and any(s<c<=ks[i+1] for c in cu): hi=min(c for c in cu if c>s)-1
        if isinstance(PR[s],list): Q=[step(s,X,p,None) for p in PR[s]]; M,q=np.max([m for m,_ in Q],0),min(v for _,v in Q)
        else: M,q=step(s,X,PR[s],None)
        put(s,M); print(s,'start %.2f'%q,int((M>.5).sum()),flush=True)
        for d,end in ((1,hi),(-1,lo)):
            m,g=R[s],grey(s); k=s
            while k!=end:
                k+=d; h=grey(k); e=carry(m,g,h)
                if ((k-s)%2==0 or k==end) and not FLOW.get(k_,(1,0))[0]<=k<=FLOW.get(k_,(1,0))[1]: m,q=step(k,X,None,e)
                else: m=e
                g=h; put(k,m)
        print(s,lo,hi,'%.0fs'%(time.time()-T0),flush=True)
    if len(sys.argv)>2:
        O=[]
        for k in np.linspace(a,b,20).round().astype(int):
            v=cv2.resize(cv2.imread(f'{T}clean/{k:05d}.png'),(960,540),interpolation=cv2.INTER_AREA); m=R[k]>.5; v[m]=(v[m]*.45+np.array([255,0,255])*.55).astype(np.uint8); v=v[200:540,150:750]; v=cv2.resize(v,(480,272)); cv2.putText(v,str(k),(8,24),0,.7,(0,255,255),2); O.append(v)
        cv2.imwrite(sys.argv[2],np.vstack([np.hstack(O[i:i+5]) for i in range(0,20,5)]),[1,86])
    print('OWN',k_,'%.0fs'%(time.time()-T0))
