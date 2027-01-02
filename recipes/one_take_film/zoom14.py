"""From the man in the field straight into the window he has just shot through: four recorded pictures of the same wall, each closer.  zoom14.py still out.jpg F.. | run part/n"""
import sys,cv2,numpy as np; sys.path[:0]=['projects/bad05','.']
from foot import scene,frame,FEED,OP
from dive import dress,sm
import lead
from pm import smooth,patch
P='/home/user/Newstate/projects/bad05/'; W,H=1920,1080; F0,F1,OA,OB=3020,3046,1994,2042
J=dict(name='zoom14',cap=(590,662,1324,740),ban=(690,90,1330,300)); AN=(940,430); PASS=.85
K=[5014,4895,4903,4931]                     # coarse to fine
def clean(k,cut):
    s,op=scene(k,extra=cut); h=patch(cv2.resize(s,(960,540),interpolation=cv2.INTER_AREA).astype(np.float32),(cv2.resize(op*255,(960,540),interpolation=cv2.INTER_AREA)>0).astype(np.uint8),110,60); e=cv2.GaussianBlur(cv2.dilate(op,np.ones((5,5),np.uint8)).astype(np.float32),(0,0),2)[...,None]; return s*(1-e)+cv2.resize(h,(W,H),interpolation=cv2.INTER_LINEAR)*e
def box(x0,y0,x1,y1,f=24): m=np.zeros((H,W),np.float32); m[y0:y1,x0:x1]=1; return cv2.GaussianBlur(m,(0,0),f)*(m>0)
yy,xx=np.mgrid[0:H,0:W].astype(np.float32)
MAG=[1,2.7,5.74,9.9]
def setup():
    raw=[frame(k) for k in K]; cut=[[(690,90,1330,300),(1270,140,1320,240),(1400,420,1450,480),(590,662,1324,740),(940,395,980,445)],[(690,90,1330,300),(530,500,630,590),(1390,420,1450,480)],[(690,90,1330,300),(1390,420,1450,480),(530,500,630,590)],[]]
    L=[clean(k,c) for k,c in zip(K[:3],cut)]
    b=frame(4979); T=np.float32      # the window's outer corners: top left, top right, bottom left
    Q=[T([[872.0,348.2],[903.6,347.9],[872.0,381.5]]),T([[892,430],[977.2,431.2],[893.2,519.2]]),T([[818.8,364.7],[1000.2,365.5],[819.8,559.5]]),T([[706.2,265.7],[1019,265.7],[706.2,601.1]])]; A=lambda a,c:np.vstack([cv2.getAffineTransform(a,c),[0,0,1]])
    S=cv2.SIFT_create(6000,contrastThreshold=.008); g=lambda q,r:cv2.cvtColor(np.clip(q,0,255).astype(np.uint8),cv2.COLOR_BGR2GRAY)[r[1]:r[3],r[0]:r[2]]; ra,rc=(745,310,1230,640),(690,255,1230,760); ka,da=S.detectAndCompute(g(b,ra),None); kc,dc=S.detectAndCompute(g(raw[3],rc),None); m=[p for p,q in cv2.BFMatcher().knnMatch(da,dc,k=2) if p.distance<.78*q.distance]; h43,i=cv2.estimateAffinePartial2D(np.float32([ka[t.queryIdx].pt for t in m])+np.float32(ra[:2]),np.float32([kc[t.trainIdx].pt for t in m])+np.float32(rc[:2]),ransacReprojThreshold=2.5); h43=np.vstack([h43,[0,0,1]]); print('4979 to 4931',h43.round(3).tolist(),int(i.sum()))
    # the sight's hair lines: two pictures, the brighter one
    w=cv2.warpPerspective(b,h43,(W,H),flags=cv2.INTER_CUBIC,borderMode=cv2.BORDER_REPLICATE); l=lambda q:cv2.GaussianBlur(q.mean(-1),(0,0),1.2); dark=np.clip((l(w)-l(raw[3])-22)/20,0,1); hair=((np.abs(xx-961)<13)|(np.abs(yy-540)<9)|((np.abs(xx-985)<110)&(np.abs(yy-545)<80)))*1.; hair=cv2.GaussianBlur(hair.astype(np.float32),(0,0),3); d=(hair*np.maximum(dark,.0))[...,None]; L.append(raw[3]*(1-d)+w*d)
    HH=[np.eye(3)]+[A(Q[0],q) for q in Q[1:]]; M=[np.ones((H,W),np.float32),box(40,40,1880,820,40),box(0,110,1075,600,24)*(1-box(1030,230,1300,620,10)),np.clip((228-np.hypot(xx-950,yy-470))/50,0,1)*np.clip((yy-262)/10,0,1)]
    # tones follow the first picture
    pane=np.float32([[868,291],[972,291],[972,572],[868,572]]); q=lambda i:cv2.perspectiveTransform(pane[None],np.linalg.inv(HH[3]) if i==0 else HH[i]@np.linalg.inv(HH[3]))[0]
    for i in (1,2,3):
        r=cv2.warpPerspective(L[i],np.linalg.inv(HH[i]@np.linalg.inv(HH[i-1])),(W,H),flags=cv2.INTER_AREA); m=cv2.warpPerspective(M[i],np.linalg.inv(HH[i]@np.linalg.inv(HH[i-1])),(W,H))>.6; pp=cv2.perspectiveTransform(pane[None],HH[i-1]@np.linalg.inv(HH[3]))[0]; c=pp.mean(0); wd=np.ptp(pp[:,1]); m&=(np.abs(xx-c[0])<2.2*wd)&(np.abs(yy-c[1])<1.3*wd); g=(L[i-1][m].mean(0)/np.maximum(r[m].mean(0),1)); print('tone',i,g.round(2),int(m.sum())); L[i]=np.clip(L[i]*g.mean(),0,255)
    return raw,L,HH,M,pane
if __name__=='__main__':
    raw,L,HH,M,pane=setup(); I3=np.linalg.inv(HH[3]); p0=cv2.perspectiveTransform(pane[None],I3)[0]; c0=p0.mean(0); print('pane in the first picture',p0.round(1).tolist()); L=[np.clip(q,0,255).astype(np.uint8) for q in L]; SM=np.log(230.)
    def zoom(u): v=min(u/PASS,1.15); s=np.exp(SM*(.12*v+.88*v**1.75)); w=sm(v/.7); t=c0*(1-w)+np.float32(AN)*w; return np.array([[s,0,t[0]-s*c0[0]],[0,s,t[1]-s*c0[1]],[0,0,1]]),s
    B={}
    def made(F,n):
        u=lambda t:float(np.clip((F-F0+1+t*.85-.42)/(F1-F0+1),0,1)); f,Bp=lead.pic(5088,F1-F); acc=0
        for i in range(n):
            x=u((i+.5)/n); Z,s=zoom(x); o=None
            for l in range(4):
                a,b=np.log(.5*MAG[l]),np.log(.9*MAG[l]); w=1. if l==0 else sm((np.log(s)-a)/(b-a))
                if w<=0 or (l<3 and s>7*MAG[l+1]): continue
                A=Z@np.linalg.inv(HH[l]); q=cv2.warpPerspective(L[l],A,(W,H),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
                if o is None: o=q
                else: m=(cv2.warpPerspective(M[l],A,(W,H),flags=cv2.INTER_LINEAR)*w)[...,None]; o=o*(1-m)+q*m
            pp=cv2.perspectiveTransform(p0[None],Z)[0]; m=np.zeros((H,W),np.uint8); cv2.fillPoly(m,[np.int32(np.clip(pp,-3e5,3e5)*16)],255,cv2.LINE_AA,4); m=m.astype(np.float32)/255; m=np.ones_like(m) if x>PASS+.02 else m; zo=1+.22*(1-x)**1.6; b=cv2.warpAffine(Bp,np.float32([[zo,0,AN[0]*(1-zo)],[0,zo,AN[1]*(1-zo)]]),(W,H),borderMode=cv2.BORDER_REPLICATE); acc=acc+o*(1-m[...,None])+b*m[...,None]
        o=acc/n; rec=frame(K[0]); x=u(.5); o=dress(o,rec,f,x,J); return o
    if sys.argv[1]=='still':
        O=[]
        for F in map(int,sys.argv[3:]): q=cv2.resize(np.clip(made(F,5),0,255).astype(np.uint8),(640,360),interpolation=cv2.INTER_AREA); cv2.putText(q,str(F),(8,350),0,.8,(0,255,255),2); O.append(q)
        while len(O)%4: O.append(O[0]*0)
        cv2.imwrite(sys.argv[2],np.vstack([np.hstack(O[i:i+4]) for i in range(0,len(O),4)]),[1,90])
    else:
        p,n=(int(v) for v in sys.argv[2].split('/'))
        for F in range(F0+p,F1,n): cv2.imwrite(P+f'f/{F:05d}.jpg',np.clip(made(F,14),0,255).astype(np.uint8),[1,97,cv2.IMWRITE_JPEG_SAMPLING_FACTOR,0x111111])
        print('ZOOMDONE',p)
