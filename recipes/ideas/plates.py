"""clean pictures of the kills for the frames in the hall: the interface goes, the strokes hide the rest -> tmp/pNN.png, tmp/pNN_h.png"""
import cv2,numpy as np,sys,time; sys.path[:0]=['projects/ideas03']; from oil import paint,light
T='projects/ideas03/tmp/'; c=cv2.VideoCapture('projects/film02/tmp/v8.mp4')
def fr(k): c.set(1,k); return c.read()[1]
def boxes(L):
    m=np.zeros((1080,1920),np.uint8)
    for b in L:
        if len(b)==3: cv2.circle(m,(b[0],b[1]),b[2],255,-1)
        else: m[b[1]:b[3],b[0]:b[2]]=255
    return m
def copy(f,L):
    """(x0,y0,x1,y1, from x, from y): a piece of clean ground over a panel, with a soft edge"""
    f=f.astype(np.float32)
    for x0,y0,x1,y1,sx,sy in L:
        w,h=x1-x0,y1-y0; p=f[sy:sy+h,sx:sx+w].copy(); a=np.zeros((h,w),np.float32); a[8:-8,8:-8]=1; a=cv2.GaussianBlur(a,(0,0),7)[...,None]; ring=f[y0:y1,x0:x1]; f[y0:y1,x0:x1]=ring*(1-a)+p*a
    return np.clip(f,0,255).astype(np.uint8)
def fill(f,m,r=9): m=cv2.dilate(m,np.ones((5,5),np.uint8)); s=cv2.resize(f,None,fx=.5,fy=.5,interpolation=cv2.INTER_AREA); q=cv2.inpaint(s,cv2.resize(m,None,fx=.5,fy=.5,interpolation=cv2.INTER_NEAREST),r,cv2.INPAINT_TELEA); q=cv2.resize(q,(1920,1080),interpolation=cv2.INTER_CUBIC); a=cv2.GaussianBlur((m>0).astype(np.float32),(0,0),2)[...,None]; return (f*(1-a)+q*a).astype(np.uint8)
def regrow(f,m,src,r=9,amp=1.):
    """panels are filled with the light around them and the texture of a clean piece of ground (x0,y0,x1,y1)"""
    x0,y0,x1,y1=src; g=f.astype(np.float32); hf=g[y0:y1,x0:x1]-cv2.GaussianBlur(g[y0:y1,x0:x1],(0,0),26); t=np.concatenate([hf,hf[:,::-1]],1); t=np.concatenate([t,t[::-1]],0); t=np.tile(t,(1080//t.shape[0]+1,1920//t.shape[1]+1,1))[:1080,:1920]; b=fill(cv2.GaussianBlur(f,(0,0),3),m,r).astype(np.float32); b=cv2.GaussianBlur(b,(0,0),9); a=cv2.GaussianBlur(cv2.dilate(m,np.ones((7,7),np.uint8)).astype(np.float32)/255,(0,0),4)[...,None]; return np.clip(g*(1-a)+(b+t*amp)*a,0,255).astype(np.uint8)
def save(n,f,**k):
    t=time.time(); p,h=paint(f,**k); cv2.imwrite(T+n+'.png',p); cv2.imwrite(T+n+'_h.png',(np.clip(h,0,1)*65535).astype(np.uint16)); cv2.imwrite(T+n+'_v.jpg',light(p,h),[1,92]); print(n,'%.1fs'%(time.time()-t),flush=True)
which=sys.argv[1:]
if 'p3' in which: save('p3',fr(1062))
if 'p8' in which: save('p8',fr(2574))
if 'p0' in which: save('p0',fr(214))
if 'p13' in which:
    f0=fr(3790); f=f0.astype(np.float32); Y,X=np.mgrid[0:1080,0:1920].astype(np.float32)
    # the sky anew: its own colours read from clean columns, the sun as it hung there
    line=np.interp(np.arange(1920),[0,60,110,150,200,330,470,610,700,800,900,960,1010,1100,1250,1420,1600,1760,1920],[30,60,150,206,232,290,330,352,372,392,404,440,452,478,484,474,476,486,470])
    c0=np.stack([np.interp(np.arange(1080),[60,150,250,350,440,520],np.median(f0[[60,150,250,350,440,455]][:,1180:1270].astype(np.float32),1)[:,k]) for k in range(3)],1); d=np.hypot(X-909,(Y-372)); glow=np.exp(-(d/330)**1.3)[...,None]; sky=c0[:,None]*np.ones((1,1920,1),np.float32); sky=cv2.GaussianBlur(sky,(0,0),9); sky=sky*(1-glow*.75)+np.float32([165,226,255])*glow*.75; sun=np.clip((171-d)/3,0,1)[...,None]; sky=sky*(1-sun)+np.float32([232,250,255])*sun
    a=np.clip((line[None]-Y)/5,0,1)[...,None]; hill=np.clip((X-60)/40,0,1)[...,None]; a=a*hill; f=f*(1-a)+sky*a; f=np.clip(f,0,255).astype(np.uint8)
    m=boxes([(120,430,610,520),(50,520,290,720),(180,600,70),(700,630,1290,830),(420,850,150),(500,700,1040,1080),(800,860,1300,1080),(170,860,90),(1745,800,100),(1575,965,90),(1360,980,80),(1450,980,70),(0,1000,1920,1080),(1600,900,1920,1080),(1730,580,60),(100,930,130),(300,970,110),(330,640,560,830),(140,440,600,520),(1570,480,1790,540),(1690,540,1770,630),(1580,400,1690,560),(1690,400,1780,500)])
    r=np.arange(1080); g0=f0.astype(np.float32); col=np.median(g0[:,1266:1322],1); col[:560]=col[560]; col[890:]=col[880:890].mean(0); col=cv2.GaussianBlur(np.repeat(col[:,None],3,1),(0,0),14); b=col[:,1:2]*np.ones((1,1920,1),np.float32); b*=(1+.10*np.sin(X/210.+1.)*np.sin(Y/90.))[...,None]
    x0,y0,x1,y1=1266,764,1600,886; hf=g0[y0:y1,x0:x1]-cv2.GaussianBlur(g0[y0:y1,x0:x1],(0,0),22); t=np.concatenate([hf,hf[:,::-1]],1); t=np.concatenate([t,t[::-1]],0); t=np.tile(t,(1080//t.shape[0]+1,1920//t.shape[1]+1,1))[:1080,:1920]; w=cv2.GaussianBlur(cv2.dilate(m,np.ones((9,9),np.uint8)).astype(np.float32)/255,(0,0),12)[...,None]; w=np.clip(w*1.3-.1,0,1)*np.clip((Y-line[None]-2)/8,0,1)[...,None]; f=np.clip(f*(1-w)+(b+t*1.25)*w,0,255).astype(np.uint8); cv2.imwrite(T+'p13_src.jpg',f); save('p13',f,sat=1.1)
if 'p1' in which:
    f=fr(645); f=copy(f,[(700,700,960,1080,440,700),(860,640,1130,1010,560,700),(600,560,700,720,520,640),(960,850,1330,1080,1000,560),(560,760,1140,960,1090,840)])
    m=boxes([(0,0,1920,60),(150,150,190),(1310,150,60),(1465,170,85),(1660,170,115),(1330,350,75),(1500,400,85),(1625,455,55),(1730,460,45),(1730,580,45),(1860,40,1900,400),(1745,800,85)]); f=fill(f,m)
    m=boxes([(150,440,660,510),(60,520,420,720),(180,590,60),(420,725,60)]); f=regrow(f,m,(430,690,640,1000)); m=boxes([(1360,980,75),(1450,980,55),(1575,965,75),(0,1050,1500,1080),(410,905,110),(210,900,60),(920,540,1100,700),(1000,790,1330,1080),(640,560,700,700)]); f=regrow(f,m,(430,690,640,1000)); save('p1',f)
if 'p9' in which:
    f=fr(2890); b=f.copy(); b[640:770,690:1250]=cv2.resize(np.stack([f[630,690:1250],f[775,690:1250]]),(560,130),interpolation=cv2.INTER_LINEAR); save('p9',b,detail=2.2)
