"""The fir tree with the fights in its glass balls.
python comp.py A F0 F1 [step]      finished pictures -> tmp/tree/FFFFF.png   (pieces A T2 C E)
python comp.py look out.jpg cols width F F F ..."""
import sys,os,json,subprocess,cv2,numpy as np; sys.path[:0]=['projects/ny27','.']
from dev import load; from tl import *; import film; from film import ss,ln; from studio import HOME
from PIL import Image,ImageDraw,ImageFont
P='projects/ny27/tmp/'; SC_=json.load(open(P+'scene.json')); B=np.array(SC_['balls']); NUM=np.array(SC_['num']); W,H=1920,1080; FT='projects/ny27/lab/fonts/'
PIECE={'A':(0,240),'T2':(2100,2160),'C':(4000,4160),'E':(4160,4640)}
NOTES=[12,19,30,40,60,68,80,86,101,110,123,140,161,180,200,206,219,240]            # the melody of the first bars
nrm=lambda v:np.asarray(v,float)/np.linalg.norm(v)
def tau(p,F):
    """moment of the camera path: the first ball stays longer"""
    t=F-PIECE[p][0]
    if p=='A': return float(np.interp(t,[0,40,80,120,150,182,240],[0,22,56,110,150,182,239]))
    return 160. if p=='E' else float(t)
PATH={p:(json.load(open(P+f'path_{n}.json')),json.load(open(P+f'key_{n}.json'))) for p,n in (('A','A'),('T2','T2'),('C','C2'),('E','C'))}
AK=[i for i in range(72) if i<=16 or i>=48 or i%2==0]; PATH['A']=([PATH['A'][0][i] for i in AK],[PATH['A'][1][i] for i in AK]); FILE={'A':AK}
class Cam:
    def __init__(s,r): s.c,t=np.array(r[:3]),np.array(r[3:6]); s.f=nrm(t-s.c); s.r=nrm(np.cross(s.f,[0,0,1.])); s.u=np.cross(s.r,s.f); s.fx=r[6]/36*W; s.N,s.zf,s.ln=r[7],r[8],r[6]/1000; s.dy=0.
    def __call__(s,Q): v=np.asarray(Q,float)-s.c; z=v@s.f; return 960+s.fx*(v@s.r)/z,540+s.dy-s.fx*(v@s.u)/z,z
    def coc(s,z): return s.ln/s.N*np.abs(z-s.zf)/np.maximum(z,1e-3)*s.ln/max(s.zf-s.ln,.01)/.036*W           # diameter of the blur in pixels
def camera(p,t): R,K=PATH[p]; R=np.array(R); return Cam([np.interp(t,K,R[:,i]) for i in range(R.shape[1])])
_L={}
def layers(p,i):
    if (p,i) not in _L:
        if len(_L)>3: _L.pop(next(iter(_L)))
        import time; f=P+f"r/{p}/{FILE[p][i] if p in FILE else i:05d}.zl"
        while not os.path.exists(f): time.sleep(3)                              # the tree is still being rendered
        _L[p,i]={k:v.astype(np.float32) for k,v in load(f).items()}
    return _L[p,i]
def disc(d):
    n=int(np.ceil(d))|1; y,x=np.mgrid[:n,:n]-(n-1)/2; k=np.clip(d/2-np.hypot(x,y)+.5,0,1).astype(np.float32); return k/k.sum()
def ball(I,cam,i,pic,cov,k=1.,flat=1.):
    """puts the picture pic (sRGB, 16:9) into ball i. cov = how much of it the rendered tree leaves visible"""
    b,R=B[i,:3],B[i,3]; x,y,z=cam(b)
    if z<.03: return I
    d=np.linalg.norm(b-cam.c); r=cam.fx*R/np.sqrt(max(d*d-R*R,1e-6)); cc=cam.coc(d-R*.7); pad=r*1.18+cc/2+3; x0,x1,y0,y1=[int(v) for v in (np.clip(x-pad,0,W),np.clip(x+pad,0,W),np.clip(y-pad,0,H),np.clip(y+pad,0,H))]
    if x1-x0<4 or y1-y0<4: return I
    gx,gy=np.meshgrid(np.arange(x0,x1)+.0,np.arange(y0,y1)+.0); D=cam.f+((gx-960)/cam.fx)[...,None]*cam.r-((gy-540-cam.dy)/cam.fx)[...,None]*cam.u; D/=np.linalg.norm(D,axis=-1,keepdims=True); q=b-cam.c; m=D@q; h=R*R-(q@q-m*m); t=m-np.sqrt(np.maximum(h,0)); N=(cam.c+D*t[...,None]-b)/R; w=nrm(cam.c-b); rb=nrm(np.cross([0,0,1.],w)); ub=np.cross(w,rb); s=np.sqrt(1-(R/d)**2); u=N@rb/s; v=N@ub/s; rho=np.hypot(u,v)
    near=float(ss(r,430,980)); a=np.clip(np.sqrt(np.maximum(h,0))*np.sign(h)*0+(np.sqrt(np.maximum(R*R-(np.linalg.norm(q)**2-m*m),0))/R*r*.5),0,1); a=np.where(h>0,a,0)
    ph,pw=pic.shape[:2]; X=(960+u*540)*(1-near)+gx*near; Y=(540-v*540)*(1-near)+gy*near; sc=pw/W; g=cv2.resize(pic,(int(pw*max(r/540,.12)/ (1 if sc==1 else 1)),int(ph*max(r/540,.12))),interpolation=cv2.INTER_AREA) if r*W/pw<380 else pic; sc=g.shape[1]/W
    g=cv2.remap(g,((X+.5)*sc-.5).astype(np.float32),((Y+.5)*sc-.5).astype(np.float32),cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT); L=-np.log(1-np.minimum(ln(g),.955))/2.05
    L=L*(1-(1-near)*(.72*np.clip(rho,0,1)**5))[...,None]*k; L=L*a[...,None]; a=a.astype(np.float32); L=L.astype(np.float32)
    if cc>1.6: K=disc(min(cc,220)); L=cv2.filter2D(L,-1,K,borderType=cv2.BORDER_REPLICATE); a=cv2.filter2D(a,-1,K,borderType=cv2.BORDER_REPLICATE)
    if cov is not None: c=cov[y0:y1,x0:x1]; c=cv2.GaussianBlur(c,(0,0),min(cc/7,22)) if cc>5 else c; o=np.clip(c/np.maximum(a,.03),0,1); o=o*(1-near)+near; L=L*o[...,None]
    I[y0:y1,x0:x1]+=L; return I
def look(I,k=1.):
    b=np.zeros_like(I); s=cv2.resize(np.minimum(I,30),(W//2,H//2),interpolation=cv2.INTER_AREA)
    for r,w in ((5,.30),(22,.16),(70,.08)):
        n=max(int(r/10),1); t=cv2.resize(s,(W//2//n,H//2//n),interpolation=cv2.INTER_AREA) if n>1 else s; b+=cv2.resize(cv2.GaussianBlur(t,(0,0),max(r/2/n,.6)),(W,H),interpolation=cv2.INTER_CUBIC)*w
    return np.clip(1-np.exp(-(I*.8+np.maximum(b,0))*1.75*k),0,1)**(1/2.2)*255
# ---------------------------------------------------------------- what hangs where
def font(n,s,wg=None):
    f=ImageFont.truetype(FT+n,s)
    if wg:
        try: f.set_variation_by_axes([wg])
        except Exception: pass
    return f
def card():
    p=P+'card.png'
    if os.path.exists(p): return cv2.imread(p)[...,::-1]
    from fx import Lights; L=Lights(); L.number('10',-.62,.30,1.0,0,.052,1.,.02,(0,1)); q=L.P; c=(q[:,0].min()+q[:,0].max())/2; I=np.zeros((H,W,3),np.float32); y,x=np.mgrid[:H,:W].astype(np.float32); I+=np.exp(-(((y-1130)/430)**2))[...,None]*np.float32([.050,.075,.155])+np.float32([.010,.016,.045]); s=np.zeros((H,W),np.float32); r=np.random.default_rng(4)
    for i in range(420): cv2.circle(s,(int(r.uniform(300,1620)*8),int(r.uniform(0,1080)*8)),int(r.uniform(1.,3.6)*8),float(r.uniform(.1,.55)),-1,cv2.LINE_AA,3)
    I+=s[...,None]*np.float32([.30,.38,.55]); G=np.zeros((H,W,3),np.float32); k=420
    for a in q: X,Y=960+(a[0]-c)*k,655-(a[1]-.30)*k; cv2.circle(G,(int(X*8),int(Y*8)),int(9*8),(1.7,1.25,.72),-1,cv2.LINE_AA,3)
    t=Image.new('L',(W,H),0); d=ImageDraw.Draw(t); f=font('Outfit.ttf',118,700); d.text((960,756),'KILLS',font=f,fill=255,anchor='mm'); f=font('Outfit.ttf',84,700); d.text((960,862),'TO MIDNIGHT',font=f,fill=255,anchor='mm'); t=np.asarray(t,np.float32)/255; I+=G+cv2.GaussianBlur(G,(0,0),9)*.8+cv2.GaussianBlur(G,(0,0),36)*.7; q_=t[...,None]*np.float32([1.35,1.20,1.0]); I=I*(1-t[...,None])+q_+cv2.GaussianBlur(q_,(0,0),16)*.35; o=(np.clip(1-np.exp(-I*1.6),0,1)**(1/2.2)*255).astype(np.uint8); cv2.imwrite(p,o[...,::-1]); return o
KS=['k1','k2','k3','k4','k5','k6','k7','k8','k9','k10']; DAY=dict(k1=372,k2=706,k3=1186,k4=1534,k5=1868,k6=2163,k7=2458,k8=3398,k9=3726,k10=4020)
ORD={17:None,18:'k1',14:'k5',13:'k6',21:'k10',22:'k2',23:'k9',19:'k3',16:'k8',24:'k4',20:'k7'}
def who(i): return ORD.get(i) or KS[(i*7+3)%10]
_s={}
def small(key,f,w=960):
    if key not in _s:
        if len(_s)>60: _s.pop(next(iter(_s)))
        _s[key]=cv2.resize(f(),(w,w*9//16),interpolation=cv2.INTER_AREA)
    return _s[key]
def lit(k,F):
    """a lit kill at a moment F frames after the shot; waits until that picture is there"""
    import time; G=EVE[k][0]+int(F); f=P+f'lit/{G:05d}.png'; w=0
    while not os.path.exists(f) and w<7200: time.sleep(2); w+=2
    return small((k,G),lambda:cv2.imread(f)[...,::-1])
def there(F):
    """film.pic falls back to the day without a word when a lit frame is missing: wait for it here"""
    import time
    while kill(F) and not os.path.exists(P+f'lit/{F:05d}.png'): time.sleep(2)
    return F
LAST=dict(k3=4,k6=4,k9=3)                       # how many of the pictures 54, 58, 62 ... have all bulbs on
def inside(p,i,F):
    """picture and strength for ball i at film frame F"""
    k=who(i)
    if p=='A':
        if i==17: return card(),1.5
        if i==18: return (film.orig(0) if F<182 else film.pic(F,'s1')),1.
        return small((k,'day'),lambda:film.orig(DAY[k])),.75
    if p=='T2':
        if i==14: return film.pic(there(min(F,2129)),'s5'),1.
        if i==13: return film.pic(max(F,2130),'s6'),1.
        return (lit(k,70) if KS.index(k)<5 else small((k,'day'),lambda:film.orig(DAY[k]))),.8
    if i==21: return film.pic(there(min(F,4039)),'s9') if p=='C' else lit('k10',150),1.
    if p=='C': return lit(k,62),.55
    n=LAST.get(k,12); j=int((F-4160)*.35/4+i*3)%(2*n-2); return lit(k,54+4*min(j,2*n-2-j)),.95      # there and back, so that no ball jumps
def lights(p,F):
    """levels of the three bulb sets and of 2027, moonlight, brightness of the reflections"""
    if p=='A':
        g=[]
        for j,t0 in enumerate((12,30,60)): n=[t for q,t in enumerate(NOTES) if t<=F and q%3==j and t>=t0]; on=float(F>=t0)*min((F-t0+1)/2,1); g.append(on*(.80+(1.1*np.exp(-(F-n[-1])/7.) if n else 0)))
        return g+[0.],1.+.0*F
    if p=='T2': e=np.exp(-((F-2100)%40)/9.); return [.95+.5*e]*3+[0.],1.
    if p=='C': return [0.]*4,1.35
    t=F-4160; e=np.exp(-(t%40)/9.) if t%160<200 else 0; o=min((t+1)/2,1)*(1+1.6*np.exp(-t/9.)); f=1-float(ss(F,4612,4632)); return [o*(.92+.28*e)*f]*3+[o*(1.+.35*e)*f],1.
def flakes(p):
    r=np.random.default_rng(11); n=2600 if p!='E' and p!='C' else 6500; lo,hi=(np.array([-1.6,-1.9,.2]),np.array([1.6,-.62,2.0])) if p in('A','T2') else (np.array([-3.4,-4.75,-.1]),np.array([4.6,-.7,2.9])); return lo,hi,r.random((n,3)),r.random((n,2))*6.28,.30*(.7+.6*r.random(n)),.0012*(.6+1.2*r.random(n)**2)
_f={}
def snow(I,p,cam,F,g):
    from night import discs
    if p not in _f: _f[p]=flakes(p)
    lo,hi,q,ph,v,rad=_f[p]; t=F/60; Q=lo+q*(hi-lo); Q[:,2]=lo[2]+np.mod(Q[:,2]-lo[2]-v*t,hi[2]-lo[2]); Q[:,0]+=.05*np.sin(ph[:,0]+t*1.3)+.03*t; Q[:,1]+=.05*np.sin(ph[:,1]+t); Q[:,0]=lo[0]+np.mod(Q[:,0]-lo[0],hi[0]-lo[0]); x,y,z=cam(Q); m=(z>.10)&(x>-60)&(x<W+60)&(y>-60)&(y<H+60); x,y,z,rr=x[m],y[m],z[m],rad[m]; r0=rr*cam.fx/z; c=cam.coc(z)/2; R=np.sqrt(r0**2+c**2+.5); a=np.clip((r0**2+.2)/R**2,0,1)*np.clip((z-.10)/.12,0,1); w=float(np.mean(g[:3])); col=(np.float32([.16,.22,.36])+np.float32([.62,.40,.20])*w)[None]*a[:,None]*1.1; discs(I,x.astype(np.float32),y.astype(np.float32),R.astype(np.float32),R.astype(np.float32),col.astype(np.float32),(R<2.).astype(np.float32)); return I
def key(p,i,F):
    """finished picture (without falling snow, linear) at key i of the path, lights and fights of film frame F"""
    O=layers(p,i); g,am=lights(p,F); I=O['amb']*am+sum(O[n]*w for n,w in zip(('gA','gB','gC','gD'),g)); w=float(np.mean(g[:3])); I+=O['ref']*(.22+.78*min(w,1.3)); I=cv2.resize(I,(W,H),interpolation=cv2.INTER_CUBIC); I=np.maximum(I,0); cam=Cam(PATH[p][0][i]); c=O['cov']; idn=np.where(c>.02,np.round(O['bid']/np.maximum(c,.02)),0).astype(int)
    for b in range(len(B)):
        m=(np.abs(idn-(b+1))<1)
        if m.sum()<12: continue
        cov=cv2.resize((c*m).astype(np.float32),(W,H),interpolation=cv2.INTER_LINEAR); pic,k=inside(p,b,F); I=ball(I,cam,b,pic,cov,k)
    return I
def rife(a,b,u,tag):
    t=P+f'tree/_{tag}_'; tool=f'{HOME}/rife'
    for n,x in (('a',a),('b',b)): cv2.imwrite(t+n+'.png',x[...,::-1].clip(0,255).astype(np.uint8),[cv2.IMWRITE_PNG_COMPRESSION,1])
    subprocess.run([f'{tool}/rife-ncnn-vulkan','-0',t+'a.png','-1',t+'b.png','-o',t+'o.png','-s',f'{u:.4f}','-m',f'{tool}/rife-v4.6','-g','-1','-j','1:1:1'],check=True,capture_output=True); return cv2.imread(t+'o.png')[...,::-1].astype(np.float32)
def digits(a,b,u,tag,p,i,t):
    """in-between picture while 2027 comes into sight: rife tears its thin dotted lines, so they are taken out of both keys and laid back by the geometry of their plane"""
    cam=camera(p,t); Q=NUM[:,:3]; to=cam(Q); G=[]; V=[]
    for g,j in ((a,i),(b,i+1)):
        c=Cam(PATH[p][0][j]); x,y,z=c(Q); m=np.zeros((H,W),np.uint8); r=float(np.clip(c.fx*.030/np.mean(z),5,16)); on=(x>-20)&(x<W+20)&(y>-20)&(y<H+20)
        for q in np.where(on)[0]: cv2.circle(m,(int(round(x[q])),int(round(y[q]))),int(round(r)),255,-1)
        if on.sum()<3: G.append(g); V.append(None); continue
        L=cv2.dilate(m,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(37,37))); h=cv2.inpaint(cv2.resize(g.clip(0,255).astype(np.uint8),(W//2,H//2),interpolation=cv2.INTER_AREA),cv2.resize(L,(W//2,H//2),interpolation=cv2.INTER_NEAREST),4,cv2.INPAINT_TELEA).astype(np.float32); l=cv2.GaussianBlur(L.astype(np.float32)/255,(0,0),3)[...,None]; G.append(g*(1-l)+cv2.resize(cv2.GaussianBlur(h,(0,0),1.5),(W,H),interpolation=cv2.INTER_LINEAR)*l); M,_=cv2.findHomography(np.stack([x,y],1).astype(np.float32),np.stack([to[0],to[1]],1).astype(np.float32),0); f=np.maximum(cv2.GaussianBlur(m.astype(np.float32)/255,(0,0),1.6),cv2.GaussianBlur(cv2.dilate(m,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(25,25))).astype(np.float32)/255,(0,0),6))
        w=lambda k,l=cv2.INTER_CUBIC:cv2.warpPerspective(k,M,(W,H),flags=l); V.append((w(g.astype(np.float32)),w(f,cv2.INTER_LINEAR),w(np.pad(np.ones((H-6,W-6),np.float32),3),cv2.INTER_LINEAR)))
    o=rife(G[0],G[1],u,tag); n=0.; d=1e-6; k=0.
    for v,wt in zip(V,(1-u,u)):
        if v is not None: n=n+v[0]*(v[2]*wt)[...,None]; k=k+v[1]*v[2]*wt; d=d+v[2]*wt
    if np.isscalar(d): return o
    k=np.clip(k/d,0,1)*(d>.02); return o*(1-k[...,None])+n/d[...,None]*k[...,None]
def frame(p,F,quick=False):
    t=tau(p,F); K=PATH[p][1]; i=int(np.clip(np.searchsorted(K,t,'right')-1,0,len(K)-1)); u=(t-K[i])/(K[min(i+1,len(K)-1)]-K[i]) if i<len(K)-1 else 0.
    if p=='E': i,u=78,0.
    g=lights(p,F)[0]; o=look(key(p,i,F))
    if u>.03 and not quick: o=(rife if not(p=='C' and 4092<=F<4122) else lambda a_,b_,u_,t_:digits(a_,b_,u_,t_,p,i,t))(o,look(key(p,i+1,F)),u,f'{p}{F}') if u<.97 else look(key(p,i+1,F))
    cam=camera(p,t if not quick else K[i]); s=np.zeros((H,W,3),np.float32); s=snow(s,p,cam,F,g); o=255*(1-(1-o/255)*(1-np.clip(s,0,1)))
    b={'A':18,'T2':14 if F<2130 else 13,'C':21}.get(p)                    # into the glass and out of it: at the very end only the fight is left
    if b is not None:
        d=np.linalg.norm(B[b,:3]-cam.c); r=cam.fx*B[b,3]/np.sqrt(d*d-B[b,3]**2); e=float(ss(r,900,1130)); o=o*(1-e)+inside(p,b,F)[0].astype(np.float32)*e if e>0 else o
    return o.clip(0,255)
if __name__=='__main__':
    if sys.argv[1]=='look':
        O=[]; c,w=int(sys.argv[3]),int(sys.argv[4]); import time
        for a in sys.argv[5:]: F=int(a); p=next(n for n,(x,y) in PIECE.items() if x<=F<y); z=time.time(); g=cv2.resize(frame(p,F,True)[...,::-1].astype(np.uint8),(w,w*9//16),interpolation=cv2.INTER_AREA); print(F,'%.1fs'%(time.time()-z),flush=True); cv2.putText(g,f'F{F}',(8,24),0,.7,(0,255,255),2); O.append(g)
        while len(O)%c: O.append(O[0]*0)
        cv2.imwrite(sys.argv[2],np.vstack([np.hstack(O[i:i+c]) for i in range(0,len(O),c)]),[1,88])
    else:
        os.makedirs(P+'tree',exist_ok=True); p=sys.argv[1]
        for F in range(int(sys.argv[2]),int(sys.argv[3]),int(sys.argv[4]) if len(sys.argv)>4 else 1):
            q=P+f'tree/{F:05d}.png'
            if os.path.exists(q): continue
            cv2.imwrite(q[:-4]+'.t.png',frame(p,F)[...,::-1].astype(np.uint8),[cv2.IMWRITE_PNG_COMPRESSION,1]); os.rename(q[:-4]+'.t.png',q)
            if F%20==0: print(p,F,flush=True)
        print('ALLTREE',p)
