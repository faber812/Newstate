"""From the fourth kill into the next fight: the camera leaves the man, runs along the iron roof and drops through the old glass of it into the house below.
python roofdive.py prep | sheet out.jpg cols width i ... | part k n [redo]  -> pc/f/<i>.png"""
import sys,os,cv2,numpy as np; sys.path[:0]=['projects/edit04','.','projects/film02']
from place import Place,RY
from scipy.spatial.transform import Rotation as Ro
I0,IH,I1=1169,1191,1206; KP=1734; OA,OB=563,-1029; W,H=1920,1080; Z='projects/edit04/cl/roofdive.npz'
ss=lambda a,b,x:(lambda t:t*t*(3-2*t))(np.clip((x-a)/(b-a),0,1))
def hud(): q=np.load('projects/edit04/cl/tc_plain.npz'); return q['T'].astype(np.float32),q['C'].astype(np.float32)
def clean(im,text,lim=.34):
    """the picture without the interface"""
    T,C=hud(); t=T[...,None]; w=np.clip((im.astype(np.float32)-C)/np.maximum(t,.3),0,255); bad=(T<lim).astype(np.uint8)
    for x0,y0,x1,y1 in text: bad[y0:y1,x0:x1]=1
    bad=cv2.dilate(bad,np.ones((7,7),np.uint8)); s=cv2.resize(w.astype(np.uint8),(960,540),interpolation=cv2.INTER_AREA); b=cv2.dilate(cv2.resize(bad,(960,540),interpolation=cv2.INTER_NEAREST),np.ones((3,3),np.uint8)); f=cv2.resize(cv2.inpaint(s,b,5,cv2.INPAINT_TELEA),(W,H),interpolation=cv2.INTER_CUBIC); m=cv2.GaussianBlur(bad.astype(np.float32),(0,0),1.5)[...,None]; m=np.maximum(m,bad[...,None]); return np.clip(w*(1-m)+f*m,0,255).astype(np.uint8)
TA=[(128,440,610,585),(610,652,1325,745),(660,520,790,600),(700,690,900,1080),(1120,500,1180,720),(900,815,1180,925)]; TB=[(60,400,300,760),(600,0,1360,90),(0,700,60,790),(1690,490,1750,545),(715,812,895,1068),(100,0,480,70)]
KS=(1724,1728,1734,1742,1753,1764,1779,1792,1806,1820); KM=1779
def prep():
    import film,sam
    rec=film.rec(KM); e=sam.embed(rec[...,::-1].copy()); m,sc=sam.decode(e,None,[(680,560,2),(1010,1079,3),(800,620,1),(800,740,1),(900,900,1),(930,1040,1)],(H,W)); M=(cv2.resize(m[int(np.argmax(sc))],(W,H))>0).astype(np.uint8); M[:585]=0; M=cv2.morphologyEx(M,cv2.MORPH_CLOSE,np.ones((41,41),np.uint8)); M=cv2.morphologyEx(M,cv2.MORPH_OPEN,np.ones((17,17),np.uint8)); n,l,st,_=cv2.connectedComponentsWithStats(M); M=(l==1+int(np.argmax(st[1:,4]))).astype(np.uint8)
    T,C=hud(); w=np.clip((rec.astype(np.float32)-C)/np.maximum(T,.3)[...,None],0,255); bad=(T<.5).astype(np.uint8); bad[812:1068,718:892]=1; bad=cv2.dilate(bad,np.ones((9,9),np.uint8)); src=((M>0)&(bad==0)).astype(np.uint8); _,lab=cv2.distanceTransformWithLabels(1-src,cv2.DIST_L2,5,labelType=cv2.DIST_LABEL_PIXEL); yx=np.argwhere(src>0); idx=np.zeros(lab.max()+1,int); idx[lab[src>0]]=np.arange(len(yx)); nn=yx[idx[lab]]; f=w[nn[...,0],nn[...,1]]; f=cv2.GaussianBlur(f,(0,0),9); man=np.where((bad>0)[...,None],f,w).astype(np.uint8); SH=np.float32([[1,0,55],[0,1,-6]]); man=cv2.warpAffine(man,SH,(W,H),borderMode=cv2.BORDER_REPLICATE); M=cv2.warpAffine(M,SH,(W,H),borderMode=cv2.BORDER_REPLICATE)
    q=np.load('projects/edit04/cl/rooftex.npz'); T=q['T']; A0,A1,B0,B1,GS=q['box']; h,w_=T.shape[:2]; a=A0+(np.arange(w_)+.5)/GS; b=B0+(np.arange(h)+.5)/GS; A,B=np.meshgrid(a,b); t=T.astype(np.float32); inside=(A>2.32)&(A<7.7)&(B>-2.02)&(B<1.18); white=(t.min(2)>165)&inside; moss=(t[...,1]>=t[...,2]-4)&(t[...,1]-t[...,0]>34)&inside; op=lambda m,n:cv2.morphologyEx(cv2.morphologyEx(m.astype(np.uint8),cv2.MORPH_OPEN,np.ones((7,7),np.uint8)),cv2.MORPH_CLOSE,np.ones((n,n),np.uint8)).astype(np.float32); g=np.maximum(op(white|moss,21)*.8,op(white,9)); cell=(A>3.62)&(A<4.24)&(B>.02)&(B<1.13); g[cell]=1; g=cv2.GaussianBlur(g,(0,0),2.5)
    pl=np.stack([clean(film.rec(k),TA) for k in KS]); rooms=np.stack([clean(film.rec(i+OB),TB,.8) for i in range(IH,I1+1)]); np.savez(Z,pl=pl,M=M,man=man,g=g.astype(np.float16),rooms=rooms); v=T.copy(); v=np.where((g>.05)[...,None],(v*(1-.6*g[...,None])+np.array((200,60,200))*.6*g[...,None]),v).astype(np.uint8)
    cv2.imwrite('projects/edit04/tmp/h1.jpg',np.vstack([cv2.resize(np.hstack([pl[0],np.where(M[...,None]>0,man,90).astype(np.uint8)]),(1920,540)),cv2.resize(v,(1920,int(1920*h/w_)))[:520],cv2.resize(np.hstack([pl[3],pl[6]]),(1920,540))]),[1,88])
class Dive:
    def __init__(s):
        import film; s.film=film; z=np.load(Z); s.pl=z['pl']; s.man=z['man'].astype(np.float32); s.M=cv2.GaussianBlur(cv2.erode(z['M'],np.ones((3,3),np.uint8)).astype(np.float32),(0,0),1.2); s.M[-3:]=s.M[-4]; s.rooms=z['rooms']; q=np.load('projects/edit04/cl/rooftex.npz'); r=np.load('projects/edit04/cl/roof.npz'); s.n,s.c=r['n'],r['c']; s.ea,s.eb=q['EA'],q['EB']; s.A0,s.A1,s.B0,s.B1,s.GS=q['box']; T=q['T'].astype(np.float32); T=np.clip(T+.9*(T-cv2.GaussianBlur(T,(0,0),1.6)),0,255); g=z['g'].astype(np.float32); s.mip=[(T,g)]
        for _ in range(4): a,b=s.mip[-1]; s.mip.append((cv2.resize(a,None,fx=.5,fy=.5,interpolation=cv2.INTER_AREA),cv2.resize(b,None,fx=.5,fy=.5,interpolation=cv2.INTER_AREA)))
        s.P=Place('r4'); s.cp=s.P.cam(KP); s.Xt=s.c+3.93*s.ea+.56*s.eb; s.T,s.Cc=hud(); s.poly=np.array([(-14,-2.62),(8.77,-2.66),(7.27,-.64),(5.94,.96),(5.47,3.49),(5.41,9.),(-14,9.)],np.float32); s.big={}; s.cams=[s.P.cam(k) for k in KS]; s.ak=np.array([(c[0]-s.c)@s.ea for c in s.cams]); s.sand=s.pl[0][700:850,240:540].astype(np.float32); v=(s.T>.6).astype(np.uint8); v[440:585,120:615]=0; v[645:750,600:1335]=0; v[560:,630:1110]=0; v[:90,100:480]=0; v[:110,600:1340]=0; v=cv2.erode(v,np.ones((9,9),np.uint8)); v[:5]=0; v[-5:]=0; v[:,:5]=0; v[:,-5:]=0; s.val=v
        # way of the camera: along the roof at its own height, then down into the opening; equal steps after the start
        C0=s.P.cam(I0+OA)[0]; at=lambda a,b,h:s.c+a*s.ea+b*s.eb+h*s.n; B=[C0,at(-1.6,-.9,3.0),at(3.1,.35,3.1),s.Xt]; t=np.linspace(0,1,2001)[:,None]; X=(1-t)**3*B[0]+3*(1-t)**2*t*B[1]+3*(1-t)*t*t*B[2]+t**3*B[3]; L=np.r_[0,np.cumsum(np.linalg.norm(np.diff(X,axis=0),axis=1))]; s.way,s.len=X,L; x=np.linspace(0,1,2001); v=ss(.02,.62,x)**1.3+.01; V=np.r_[0,np.cumsum((v[1:]+v[:-1])/2)]; s.sx,s.sv=x,V/V[-1]*L[-1]
    def cam(s,i):
        C,R,f=s.P.cam(min(i,IH-1)+OA); u=float(np.clip((i-I0)/(IH-I0),0,1)); d=np.interp(u,s.sx,s.sv); q=d/s.len[-1]; C=np.array([np.interp(d,s.len,s.way[:,k]) for k in range(3)])+(C-s.way[0])*(1-q)**2; w=float(ss(.06,.62,u)); z=s.Xt-s.n*.35-C; z/=np.linalg.norm(z); z=R[2]*(1-w)+z*w; z/=np.linalg.norm(z); up=-R[1]*(1-w)+w*(s.ea*.95-s.eb*.30+s.n*.35); x=np.cross(z,up); x/=np.linalg.norm(x); return C,np.stack([x,np.cross(z,x),z]),f
    def left(s,i): u=float(np.clip((i-I0)/(IH-I0),0,1)); return s.len[-1]-np.interp(u,s.sx,s.sv)
    def drop(s,i):
        """height over the recorded camera of the room, turn of the picture"""
        D0=1.15
        if i<IH: return D0+s.left(i),-12.
        d=D0*np.exp(-(i-IH)*.42); return d*(1-ss(I1-5,I1,i)),-12.*float(d/D0)**.8*(1-ss(I1-5,I1,i))
    def room(s,i,c=(960.,540.)):
        j=int(np.clip(np.floor(i),IH,I1))-IH
        if j not in s.big:
            a=s.rooms[j]; b=cv2.copyMakeBorder(a,540,540,960,960,cv2.BORDER_REFLECT_101).astype(np.float32); yy,xx=np.mgrid[0:b.shape[0],0:b.shape[1]].astype(np.float32); o=np.maximum(np.maximum(960-xx,xx-2879)/960,np.maximum(540-yy,yy-1619)/540); o=np.clip(o,0,1); sm=cv2.resize(cv2.GaussianBlur(cv2.resize(b,None,fx=.25,fy=.25,interpolation=cv2.INTER_AREA),(0,0),9),(b.shape[1],b.shape[0])); k=np.clip(o*5,0,1)[...,None]; s.big={j:(b*(1-k)+sm*k)*(1-.75*np.clip(o*1.6,0,1))[...,None]} if len(s.big)>2 else {**s.big,j:(b*(1-k)+sm*k)*(1-.75*np.clip(o*1.6,0,1))[...,None]}
        D,a=s.drop(i); k=3.5/(3.5+D); M=cv2.getRotationMatrix2D((1920,1080),a,k); M[:,2]+=np.array(c)-(1920,1080); return cv2.warpAffine(s.big[j],M,(W,H),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,borderValue=(20,16,10))
    def one(s,i):
        if i>=IH: return s.room(i)
        C,R,f=s.cam(i); Cp,Rp,fp=s.cp; xs=(np.arange(W)+.5-960)/f; ys=(np.arange(H)+.5-540)/(f*RY); D=xs[None,:,None]*R[0]+ys[:,None,None]*R[1]+R[2]; u=(i-I0)/(IH-I0)
        def board(cam,dist):
            Cp,Rp,fp=cam; dn=D@Rp[2]; t=(dist-(C-Cp)@Rp[2])/np.where(np.abs(dn)<1e-4,1e-4,dn); X=(C-Cp)+D*t[...,None]; x=(960+fp*(X@Rp[0])/dist-.5).astype(np.float32); y=(540+fp*RY*(X@Rp[1])/dist-.5).astype(np.float32); return x,y,t>.05
        # the country round the roof from the recorded pictures taken nearest to this point, the interface and the man left out
        cost=np.abs(s.ak-(C-s.c)@s.ea)/3+np.array([np.degrees(np.arccos(np.clip(c[1][2]@R[2],-1,1))) for c in s.cams])/30; od=np.argsort(cost); o=None; miss=np.ones((H,W),bool)
        for n,j in enumerate(od):
            x,y,ok=board(s.cams[j],24.); q=ok&(cv2.remap(s.val,x,y,cv2.INTER_NEAREST,borderMode=cv2.BORDER_CONSTANT,borderValue=0)>0); col=cv2.remap(s.pl[j],x,y,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
            if o is None: o=col.copy()
            else: k=miss&q; o[k]=col[k]
            miss&=~q
            if miss.mean()<.004: break
        # below all of them: the sand of the yard on the level of the ground
        if miss.any():
            dz=D[...,2]; t=np.clip((-3.6-C[2])/np.where(dz>-.05,-.05,dz),0,60); gx=(C[0]+D[...,0]*t)*58; gy=(C[1]+D[...,1]*t)*58; tri=lambda v,n:n-1-np.abs(np.mod(v,2*(n-1))-(n-1)); gr=cv2.remap(s.sand,tri(gx,s.sand.shape[1]).astype(np.float32),tri(gy,s.sand.shape[0]).astype(np.float32),cv2.INTER_LINEAR); mk=cv2.GaussianBlur(miss.astype(np.float32),(0,0),3)[...,None]*(dz<-.06)[...,None]; o=o*(1-mk)+gr*mk
        dn=D@s.n; t=((s.c-C)@s.n)/np.where(np.abs(dn)<1e-5,1e-5,dn); X=C+D*t[...,None]-s.c; a=(X@s.ea).astype(np.float32); b=(X@s.eb).astype(np.float32); hit=(t>.01)
        foot=np.clip(t*np.linalg.norm(D,axis=-1)/f*s.GS/np.maximum(np.abs(dn)/np.linalg.norm(D,axis=-1),.18)**.5,1e-3,15.); lv=np.clip(np.log2(foot),0,len(s.mip)-1.001); c=np.zeros((H,W,3),np.float32); g=np.zeros((H,W),np.float32)
        for l,(T,G) in enumerate(s.mip):
            w=np.clip(1-np.abs(lv-l),0,1).astype(np.float32)
            if w[hit].max(initial=0)<=0: continue
            mx=((a-s.A0)*s.GS/2**l-.5).astype(np.float32); my=((b-s.B0)*s.GS/2**l-.5).astype(np.float32); c+=cv2.remap(T,mx,my,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT_101)*w[...,None]; g+=cv2.remap(G,mx,my,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,borderValue=0)*w
        # the roof's outline, soft by one pixel
        al=np.ones((H,W),np.float32); px=np.maximum(foot/s.GS,.004)
        for (x0,y0),(x1,y1) in zip(s.poly,np.roll(s.poly,-1,0)): e=np.array([x1-x0,y1-y0]); e=e/np.linalg.norm(e); al=np.minimum(al,np.clip(((a-x0)*-e[1]+(b-y0)*e[0])/px+.5,0,1))
        al=al*hit; gl=float(ss(.45,.8,u))
        if gl>0:
            q=(s.Xt-C)@R.T; cx,cy=(960+f*q[0]/max(q[2],.05),540+f*RY*q[1]/max(q[2],.05)); r=s.room(i,(float(np.clip(cx,-400,2300)),float(np.clip(cy,-300,1400)))); st=(np.abs(dn)/np.linalg.norm(D,axis=-1)).astype(np.float32); k=(g*gl*ss(.3,.62,st).astype(np.float32))[...,None]; c=c*(1-k)+r*k
        o=o*(1-al[...,None])+c*al[...,None]
        x,y,ok=board(s.cp,3.1); m=cv2.remap(s.M,x,y,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,borderValue=0); below=(y>H-3)&(x>640)&(x<1130)&(y<H+1500); m=np.where(y>H-4,cv2.remap(s.M,x,np.full_like(y,H-5),cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,borderValue=0),m)*ok
        if m.max()>0: o=o*(1-m[...,None])+cv2.remap(s.man,x,np.minimum(y,H-4),cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)*m[...,None]
        return o
    def pic(s,i,n=9):
        sh=.62; A=[s.one(i+sh*(j/(n-1)-.5)) for j in range(n)] if i>I0 else [s.one(i)]
        if i==IH-1: A=[s.one(min(i+sh*(j/(n-1)-.5),IH-.06)) for j in range(n)]
        if i>=IH: A=[s.one(max(i+sh*(j/(n-1)-.5),IH)) for j in range(n)]
        o=sum(A)/len(A); rec=s.film.rec(i+(OA if i<IH else OB)).astype(np.float32); t=s.T[...,None]
        if i<IH: g=1-float(ss(I0+3,I0+10,i)); g2=1-float(ss(I0,I0+4,i))
        else: pl=s.rooms[i-IH].astype(np.float32); g=float(ss(IH+5,I1-1,i)); g2=float(ss(I1-4,I1,i))
        if i<IH: L=t*o+s.Cc; o=o*(1-g)+L*g; o=o*(1-g2)+rec*g2
        else: D=rec-(t*pl+s.Cc); o=o*(1-g)+(t*o+s.Cc+D)*g; o=o*(1-g2)+rec*g2
        return o
def own(i): return f'projects/edit04/pc/f/{i:05d}.png'
if __name__=='__main__':
    m=sys.argv[1]
    if m=='prep': prep()
    elif m=='sheet':
        S=Dive(); o,c,w=sys.argv[2],int(sys.argv[3]),int(sys.argv[4]); L=[]
        for i in map(int,sys.argv[5:]): q=cv2.resize(np.clip(S.pic(i,3 if w<900 else 7),0,255).astype(np.uint8),(w,w*9//16),interpolation=cv2.INTER_AREA); cv2.putText(q,str(i),(8,30),0,w/900,(0,255,255),2); L.append(q)
        while len(L)%c: L.append(L[0]*0)
        cv2.imwrite(o,np.vstack([np.hstack(L[j:j+c]) for j in range(0,len(L),c)]),[1,88])
    else:
        S=Dive(); k,n=int(sys.argv[2]),int(sys.argv[3])
        for i in range(I0+k,I1+1,n):
            if os.path.exists(own(i)) and 'redo' not in sys.argv: continue
            q=S.pic(i,11); d=np.random.default_rng(i).uniform(-.5,.5,(H,W))[...,None]; cv2.imwrite(own(i)+'.t.png',np.clip(q+d+.5,0,255).astype(np.uint8),[1,1]); os.replace(own(i)+'.t.png',own(i)); print(i,end=' ',flush=True)
