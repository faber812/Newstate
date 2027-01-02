"""The joins of the two-camera fight.  joins.py t2|t5|j6 [step]   -> f/F.jpg (film frame number)"""
import sys,os,cv2,numpy as np; sys.path[:0]=['projects/bad05','.']
from seg import film
from crop import crop,pic
OUT='projects/bad05/f/'; PL='projects/bad05/pl/'
from his2 import H,mbox
def B(k): return H(k)
def save(F,o): cv2.imwrite(OUT+f'{F:05d}.jpg',np.clip(o,0,255).astype(np.uint8),[1,97,cv2.IMWRITE_JPEG_SAMPLING_FACTOR,0x111111])
def over(o,im,a): return o*(1-a[...,None])+im*a[...,None]
def box(x0,y0,x1,y1,s=2): m=np.zeros((1080,1920),np.float32); m[y0:y1,x0:x1]=1; return cv2.GaussianBlur(m,(0,0),s)
sm=lambda x:(lambda u:u*u*(3-2*u))(float(np.clip(x,0,1)))
def t2(step=1):
    """one hard cut on the beat (F375): the other camera runs on until then"""
    for i in range(5): save(370+i,B(1242+i).astype(np.float32))
def t5(step=1):
    L=cv2.imread(PL+'a686.png').astype(np.float32); R=cv2.imread(PL+'b1405.png').astype(np.float32); C=np.concatenate([L,R,R[:,::-1]],1); cap=film('a',683).astype(np.float32); cm=box(686,662,1236,742); m0,m1=.33,.02; H=lambda u:(u**3-2*u*u+u)*m0+(3*u*u-2*u**3)+(u**3-u*u)*m1; N=9; end=B(1405).astype(np.float32)
    for F in range(526,534,step):
        u=(F-525)/N; x=1920*H(u); v=1920*(H(min(u+.5/N,1))-H(u-.5/N)); w=max(int(v*.55)|1,1); q=cv2.blur(C[:,max(int(x)-w,0):int(x)+1920+w],(w,1),borderType=cv2.BORDER_REPLICATE); o=q[:,int(x)-max(int(x)-w,0):][:,:1920]; o=over(o,cap,cm*(1-sm((F-527)/4.))); t=sm((F-530)/3.); o=over(o,end,np.full((1080,1920),t,np.float32)) if x>1890 else over(o,end,box(290,604,1366,761)*t); save(F,o)
def j6(step=1):
    import lead; old=cv2.imread(PL+'a1495.png').astype(np.float32); room=lead.still(1495)[1].copy(); win=cv2.imread(PL+'win3.png').astype(np.float32); rec=film('a',1495).astype(np.float32); ins=cv2.imread(PL+'b1421.png').astype(np.float32)
    # the corner of the frame that a button hid; the sight's little cross
    win[190:285,1535:1735]=cv2.addWeighted(win[190:285,1335:1535],1,win[190:285,1335:1535],0,0)
    for im in (win,room): mg=((im[...,1]<im[...,0]*.55)&(im[...,1]<im[...,2]*.55)&(im[...,2]>90)).astype(np.uint8); mg[:int(im.shape[0]*.3)]=0; r=cv2.inpaint(np.clip(im,0,255).astype(np.uint8),cv2.dilate(mg[:,:],np.ones((9,9),np.uint8)) if im is win else cv2.dilate(mg*(np.arange(1920)[None]>880)*(np.arange(1920)[None]<1040)*(np.arange(1080)[:,None]<620),np.ones((5,5),np.uint8)),5,cv2.INPAINT_TELEA); im[:]=r
    P=[[(283,188),(613,188),(600,803),(293,757)],[(678,190),(1066,193),(1015,852),(662,806)]]; pm=np.zeros(win.shape[:2],np.uint8)
    for p in P: cv2.fillPoly(pm,[np.int32(np.float32(p)/.6*16)],255,cv2.LINE_AA,4)
    pm=cv2.GaussianBlur(pm.astype(np.float32)/255,(0,0),1.5); p0=np.array([1183.,329.]); N=23; s0=15.; cap=B(1422).astype(np.float32); cm=box(*mbox((405,575,1405,770))); from foot import put,frame,FEED; r0=frame(1495); fm=box(*FEED,6); RM=[room]
    def one(u,Q=np.eye(3)):
        e=1-(1-u)**2.3; s=np.exp(np.log(s0)*(1-e)); w=(s-1)/(s0-1); w=w**.5; c=p0+(np.array([960.,540.])-p0)*w; M=np.float32((Q@np.array([[s,0,c[0]-s*p0[0]],[0,s,c[1]-s*p0[1]],[0,0,1]]))[:2]); o=cv2.warpAffine(RM[0],M,(1920,1080),flags=cv2.INTER_CUBIC if s<1.02 else cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
        W=M@np.array([[1/3,0,700],[0,1/3,40],[0,0,1]]); fl=cv2.INTER_AREA if s<3 else cv2.INTER_LINEAR; a=cv2.warpAffine(win if s>=1.5 else cv2.GaussianBlur(win,(0,0),max(.01,1.5/s-.6)) ,np.float32(W),(1920,1080),flags=cv2.INTER_LINEAR); m=np.zeros(win.shape[:2],np.float32); m[40:-40,40:-40]=1; m=cv2.GaussianBlur(m,(0,0),15); m=cv2.warpAffine(m,np.float32(W),(1920,1080)); o=over(o,a,m*float(np.clip((s-1.)/.6,0,1)))
        g=cv2.warpAffine(pm,np.float32(W),(1920,1080)); ys,xs=np.where(g[::4,::4]>.02); bx=(xs.min()*4,ys.min()*4,xs.max()*4+4,ys.max()*4+4) if len(xs) else (0,0,1920,1080); q=e
        for q in np.linspace(e,0,60):          # as wide as the lens allows, but it always fills the window
            r=1-.42*q; ci=np.array([960.,540.])*(1-q)+np.array([1075.,330.])*q
            if ci[0]-r*960<=bx[0] and ci[1]-r*540<=bx[1] and ci[0]+r*960>=bx[2] and ci[1]+r*540>=bx[3]: break
        I=cv2.warpAffine(ins,np.float32([[r,0,ci[0]-r*960],[0,r,ci[1]-r*540]]),(1920,1080),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE); return over(o,I*(.96),g*(1-sm((u-.62)/.34))),s
    for F in range(552,575,step):
        RM[0]=over(room,old,fm*(1-sm((F-561)/7.)))
        u=(F-551)/(N+1); S=[]; n=7; rec,_=lead.pic(1495,573-F)
        for d in np.linspace(-.3,.3,n): q,s=one(float(np.clip(u+d/(N+1),0,1)),lead.back(1495,573-F-d)); S.append(q)
        o=sum(S)/n; real=B(F+871).astype(np.float32) if F<557 else None
        if real is not None: o=over(o,real,(1-sm((F-551)/5.))*np.ones((1080,1920),np.float32))
        o=over(o,cap,cm*(1-sm((F-556)/5.))); t=sm((F-564)/8.); o=put(o,r0,0.,0.,t); t=sm((F-571)/4.); o=o*(1-t)+rec*t; save(F,o)
if __name__=='__main__':
    os.makedirs(OUT,exist_ok=True); globals()[sys.argv[1]](int(sys.argv[2]) if len(sys.argv)>2 else 1)
