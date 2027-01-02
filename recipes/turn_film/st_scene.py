"""Stopped time (kill 2): the street of frame 686 as a place to fly through.
Scene().view(C,R,f,w,h,...) ; st_scene.py try out.jpg x,y,z,yaw,pitch,f[,turn] ..."""
import sys,cv2,numpy as np; sys.path[:0]=['projects/edit04','.']
from st_ground import cam,X0,X1,Y0,Y1,S as GS,ZS,RY,GW,GH,dz4
from st_tex import PT,poly,G_L,G_B,G_R,fillv
from mesh import draw
import st_pano
W,H=1920,1080
C6,R6,F6,V6=cam(686); C8,R8,F8,V8=cam(648)
def px(X,C=C6,R=R6,F=F6,k=2.): p=(np.asarray(X,float)-C)@np.asarray(R).T; return np.stack([(W/2+F*p[...,0]/p[...,2])*k,(H/2+F*RY*p[...,1]/p[...,2])*k,p[...,2]],-1)          # 4K pixel of a world point (world Z = height+ZS)
def street(x,y,C=C6,R=R6,F=F6): d=np.array([(x/2-W/2)/F,(y/2-H/2)/(F*RY),1.])@R; return C+d*(ZS-C[2])/d[2]
def look(yaw,pitch,roll=0):
    y,p,r=np.radians([yaw,pitch,roll]); f=np.array([np.sin(y)*np.cos(p),np.cos(y)*np.cos(p),np.sin(p)]); a=np.array([np.cos(y),-np.sin(y),0]); R=np.stack([a,-np.cross(a,f),f]); c,s=np.cos(r),np.sin(r); return np.array([[c,s,0],[-s,c,0],[0,0,1.]])@R
def crisp(im,k=1.,s=3.): a=cv2.bilateralFilter(np.clip(im,0,255).astype(np.uint8),9,26,5).astype(np.float32); return np.clip(a+k*(a-cv2.GaussianBlur(a,(0,0),s)),0,255)
class Flat:
    """upright picture in the world: bottom middle P, direction a (unit, along the picture's x), size w x h metres (h0 = metres under the street), tex BGRA premultiplied float32"""
    def __init__(s,tex,P,a,w,h,h0=0.):
        s.P=np.asarray(P,float); s.a=np.asarray(a,float)/np.linalg.norm(a); s.w,s.h,s.h0=w,h,h0; t=tex.astype(np.float32); t[...,:3]*=t[...,3:]/255; s.m=[t]
        while min(s.m[-1].shape[:2])>24: s.m.append(cv2.resize(s.m[-1],None,fx=.5,fy=.5,interpolation=cv2.INTER_AREA))
    def draw(s,o,zb,C,R,f,w,h,a=None,P=None,test=True,gain=None,alpha=1.,push=0.):
        a=s.a if a is None else a/np.linalg.norm(a); P=s.P if P is None else P; q=lambda u,v:P+a*(u-.5)*s.w+np.array([0,0,1.])*(v-s.h0); k=w/W; c=[]
        for u,v in ((0,s.h),(1,s.h),(1,0),(0,0)):
            p=R@(q(u,v)-C)
            if p[2]<.15: return o
            c.append((w/2+f*k*p[0]/p[2],h/2+f*k*RY*p[1]/p[2],p[2]))
        c=np.array(c); wid=np.hypot(*(c[1,:2]-c[0,:2])); hei=np.hypot(*(c[3,:2]-c[0,:2])); r=max(s.m[0].shape[1]/max(wid,1),s.m[0].shape[0]/max(hei,1)); l=int(np.clip(np.floor(np.log2(max(r,1))+.35),0,len(s.m)-1)); t=s.m[l]; th,tw=t.shape[:2]
        M=cv2.getPerspectiveTransform(np.float32([[0,0],[tw,0],[tw,th],[0,th]])-.5,np.float32(c[:,:2])-.5); x0=int(max(0,c[:,0].min()-2)); x1=int(min(w,c[:,0].max()+3)); y0=int(max(0,c[:,1].min()-2)); y1=int(min(h,c[:,1].max()+3))
        if x1<=x0 or y1<=y0: return o
        M=np.array([[1,0,-x0],[0,1,-y0],[0,0,1.]])@M; z=cv2.warpPerspective(t,M,(x1-x0,y1-y0),flags=cv2.INTER_LINEAR,borderValue=0); al=z[...,3:]/255*alpha; col=z[...,:3]*alpha
        if test:          # hidden by what stands in front
            n=np.cross(a,[0,0,1.]); d=(P-C)@n; u_,v_=np.meshgrid((np.arange(x0,x1)+.5-w/2)/(f*k),(np.arange(y0,y1)+.5-h/2)/(f*k*RY)); iz=(u_*(R[0]@n)+v_*(R[1]@n)+(R[2]@n))/(d if abs(d)>1e-6 else 1e-6); vis=cv2.GaussianBlur((iz*(1+push)>=zb[y0:y1,x0:x1]*.985).astype(np.float32),(3,3),0)[...,None]; al=al*vis; col=col*vis
        if gain is not None: col=col*gain
        o[y0:y1,x0:x1]=o[y0:y1,x0:x1]*(1-al)+col; return o
turn_=lambda t:float(np.clip(t,0,1))
class Scene:
    def __init__(s):
        q=np.load('projects/edit04/cl/st_tex.npz'); s.A=q['A']; s.OA=q['OA'].copy(); s.OA[:300]=False; s.OA[:,:520]=False; n_=np.load('projects/edit04/cl/st_pano.npz'); s.B=n_['P']; s.OB=n_['O']; s.YA,s.PB,s.RES=st_pano.YA,st_pano.PB,st_pano.RES
        def pts(inv,C,R,F,u0,v0): h,w=inv.shape; u,v=np.meshgrid((np.arange(w)*4+1.5+u0)/2,(np.arange(h)*4+1.5+v0)/2); z=1/np.maximum(inv,1e-4); c=np.stack([(u-W/2)/F*z,(v-H/2)/(F*RY)*z,z],-1); return (c@R+C).astype(np.float32),np.stack([(u*2-u0),(v*2-v0)],-1).astype(np.float32)
        s.XA,s.UA=pts(q['VA'],C6,R6,F6,0,0); Y_,A_,D_=n_['Y'],n_['A'],n_['D']; s.XB=(np.stack([np.sin(Y_)*np.cos(A_),np.cos(Y_)*np.cos(A_),np.sin(A_)],-1)/np.maximum(D_,1/90.)[...,None]+C8).astype(np.float32); i_,j_=np.meshgrid(np.arange(Y_.shape[1])*4+2.,np.arange(Y_.shape[0])*4+2.); s.UB=np.stack([i_,j_],-1).astype(np.float32)
        g=np.load('projects/edit04/cl/st_ground.npz'); G=g['g']; ok=g['ok']; t=cv2.resize(G,None,fx=.25,fy=.25,interpolation=cv2.INTER_AREA); b=cv2.resize((~ok).astype(np.uint8),(t.shape[1],t.shape[0]),interpolation=cv2.INTER_NEAREST)
        okm=cv2.erode(1-b,np.ones((5,5),np.uint8)); okm[((t[...,0].astype(int)-t[...,2])>120)&(t[...,0]>190)]=0; t1=t.astype(np.float32); kn=okm.copy(); dr=np.array([.9696,.2449]); hh_,ww_=t.shape[:2]; zone_=np.zeros_like(b); ry=lambda Y:int((Y1-Y)*GS/4); rx=lambda X:int((X-X0)*GS/4); zone_[ry(27):ry(9),rx(-16):rx(9)]=1; r0=ry(27); 
        for sh in (1.6,-1.6,3.2,-3.2,4.8,-4.8,6.4,-6.4,8,-8,9.6,-9.6,11.2,12.8,14.4):
            dx,dy=sh*dr[0]*GS/4,-sh*dr[1]*GS/4; M=np.float32([[1,0,dx],[0,1,dy]]); sv=cv2.warpAffine(t,M,(ww_,hh_),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP).astype(np.float32); sk=cv2.warpAffine(okm,M,(ww_,hh_),flags=cv2.INTER_NEAREST|cv2.WARP_INVERSE_MAP); new=(kn==0)&(sk>0)&(zone_>0)
            if new.sum()==0: continue
            a=cv2.GaussianBlur(cv2.dilate(new.astype(np.uint8),np.ones((9,9),np.uint8)).astype(np.float32),(0,0),3)*(sk>0); rg=(a>.05)&(kn>0); g_=np.median(t1[rg],0)/np.maximum(np.median(sv[rg],0),1) if rg.sum()>50 else np.ones(3); g_=np.clip(g_,.8,1.25); w_=np.where(new,1.,np.clip(a*2-1,0,1)*(zone_>0))[...,None]; t1=t1*(1-w_)+sv*g_*w_; kn[new]=1
        t1=np.clip(t1,0,255).astype(np.uint8); b=(1-kn).astype(np.uint8); small=cv2.morphologyEx(b,cv2.MORPH_OPEN,np.ones((45,45),np.uint8)); hole=(b>0)&(small==0); t1=cv2.inpaint(t1,hole.astype(np.uint8),7,cv2.INPAINT_TELEA); f=np.stack([fillv(t1[...,c].astype(np.float32),small>0,8) for c in range(3)],-1); t1=np.where((small>0)[...,None],f,t1).astype(np.uint8); ok=ok&(cv2.resize(okm,(ok.shape[1],ok.shape[0]),interpolation=cv2.INTER_NEAREST)>0); up=cv2.resize(t1,(G.shape[1],G.shape[0]),interpolation=cv2.INTER_CUBIC); mk=cv2.GaussianBlur((~ok).astype(np.float32),(0,0),3)[...,None]; mk=np.maximum(mk,(~ok)[...,None]); G=(G*(1-mk)+up*mk).astype(np.uint8); s.G=[G]
        for _ in range(4): s.G.append(cv2.resize(s.G[-1],None,fx=.5,fy=.5,interpolation=cv2.INTER_AREA))
        s.gate(); s.fire(); s.relief(); s.foe(); s.fence(); s.same(); s.bits()
    def gate(s):
        f,_=dz4(cv2.imread('projects/edit04/tmp/live4k_648.png')); hh=14.; K=np.zeros((61,61),np.float32); cv2.line(K,(30-8,30+27),(30+8,30-27),1,1,cv2.LINE_AA); K/=K.sum(); leg=poly(f.shape[:2],[[(2395,880),(2500,905),(2640,455),(2530,455)]],255); lm=cv2.GaussianBlur(leg,(0,0),4)[...,None]/255.; b_=cv2.filter2D(f[300:1000,2300:2750],-1,K); f[300:1000,2300:2750]=(f[300:1000,2300:2750]*(1-lm[300:1000,2300:2750])+b_*lm[300:1000,2300:2750]).astype(np.uint8); res=90; PL=(street(2425,870,C8,R8,F8)+street(2467,895,C8,R8,F8))/2; PR_=(street(3247,845,C8,R8,F8)+street(3350,865,C8,R8,F8))/2; a=PR_-PL; L=np.linalg.norm(a); a/=L; m0=4.; w=L+2*m0; Pm=(PL+PR_)/2; nx,ny=int(w*res),int(hh*res); u,v=np.meshgrid((np.arange(nx)+.5)/res-w/2,hh-(np.arange(ny)+.5)/res); X=Pm+a*u[...,None]+np.array([0,0,1.])*v[...,None]; p=px(X,C8,R8,F8); mp=(p[...,0]-.5).astype(np.float32),(p[...,1]-.5).astype(np.float32); c=cv2.remap(f,*mp,cv2.INTER_CUBIC); c=crisp(c,.7); s.g={}
        for n,P in (('L',G_L+G_B),('R',G_R)):
            al=cv2.remap(cv2.GaussianBlur(cv2.erode(poly(f.shape[:2],P,255),np.ones((3,3))),(0,0),1.),*mp,cv2.INTER_LINEAR); s.g[n]=Flat(np.dstack([c,al]),Pm,a,w,hh)
    def fire(s):
        f,_=dz4(cv2.imread('projects/edit04/tmp/live4k_686.png')); o=f.astype(np.float32); w=np.clip((o[...,2]-.55*o[...,0]-55)/70,0,1)*np.clip((o[...,2]-95)/50,0,1); E=lambda n:cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(n,n)); k=poly(f.shape[:2],[[(2700,255),(2810,250),(2835,330),(2880,250),(2960,170),(2990,0),(3460,0),(3590,200),(3700,420),(3680,820),(2630,820),(2600,600),(2600,440),(2640,330)]])
        ic=poly(f.shape[:2],[[(3290,0),(3480,0),(3480,170),(3290,170)]]); f2=cv2.inpaint(f[:900:2,2400:3800:2],ic[:900:2,2400:3800:2],9,cv2.INPAINT_TELEA); g=o.copy(); m=cv2.GaussianBlur(ic.astype(np.float32),(0,0),4)[...,None]; g[:900,2400:3800]=g[:900,2400:3800]*(1-m[:900,2400:3800])+cv2.resize(f2,(1400,900),interpolation=cv2.INTER_CUBIC)*m[:900,2400:3800]
        core=((w>.5)&(k>0)).astype(np.uint8); core=cv2.morphologyEx(core,cv2.MORPH_CLOSE,E(31)); ff=np.pad(core[:900,2400:3800],1); ff[0]=1; n,l,st,_=cv2.connectedComponentsWithStats(1-ff); big=np.isin(l,1+np.where(st[1:,4]>6000)[0]); core[:900,2400:3800]=(~big)[1:-1,1:-1]; top=np.clip(np.arange(f.shape[0])/220.,0,1)[:,None]; al=np.maximum(w*(k>0),cv2.GaussianBlur(cv2.erode(core,E(9)).astype(np.float32),(0,0),4)*(.35+.65*top)); al=cv2.GaussianBlur(al*(k>0),(0,0),1.2); al*=1-cv2.GaussianBlur(cv2.dilate(ic,np.ones((9,9),np.uint8)).astype(np.float32),(0,0),9)
        L,R_=street(2650,800),street(3600,726); a=R_-L; l=np.linalg.norm(a); a/=l; m0=2.; res=90; w_,h_,h0=l+2*m0,15.,1.6; Pm=(L+R_)/2; nx,ny=int(w_*res),int((h_)*res); u,v=np.meshgrid((np.arange(nx)+.5)/res-w_/2,h_-h0-(np.arange(ny)+.5)/res); X=Pm+a*u[...,None]+np.array([0,0,1.])*v[...,None]; p=px(X); y=p[...,1]-.5; yy=np.abs(y); g_=cv2.remap(g,(p[...,0]-.5).astype(np.float32),yy.astype(np.float32),cv2.INTER_CUBIC); q=cv2.remap(al.astype(np.float32),(p[...,0]-.5).astype(np.float32),yy.astype(np.float32),cv2.INTER_LINEAR); r=np.random.default_rng(3); no=cv2.resize(cv2.GaussianBlur(r.normal(0,1,(ny//20+1,nx//20+1)).astype(np.float32),(0,0),1.2),(nx,ny),interpolation=cv2.INTER_CUBIC); no/=no.std(); q*=np.clip((y+70+32*no)/150.,0,1); ins=cv2.erode((q>.93).astype(np.uint8),np.ones((13,13),np.uint8)); sm=cv2.resize(np.clip(g_,0,255).astype(np.uint8),None,fx=.25,fy=.25,interpolation=cv2.INTER_AREA); im=cv2.resize(ins,(sm.shape[1],sm.shape[0]),interpolation=cv2.INTER_NEAREST); nr=cv2.dilate((cv2.resize(q,(sm.shape[1],sm.shape[0]))>.02).astype(np.uint8),np.ones((5,5),np.uint8)); ex=cv2.inpaint(sm,((im==0)&(nr>0)).astype(np.uint8),5,cv2.INPAINT_TELEA); ex=cv2.resize(ex,(nx,ny),interpolation=cv2.INTER_CUBIC).astype(np.float32); ke=cv2.GaussianBlur(ins.astype(np.float32),(0,0),5)[...,None]; low=np.clip((y-260)/200.,0,1)[...,None]; ke=1-(1-ke)*low*(1-np.clip((v-.2)/1.,0,0))[...,None]; g_=np.clip(g_,0,255)*ke+ex*(1-ke); foot=np.clip((v+.05)/.55,0,1); q=q*(foot*foot*(3-2*foot)); s.f=Flat(np.dstack([np.clip(g_,0,255),q*255]),Pm,a,w_,h_,h0); s.fa=a; s.fP=Pm
    def same(s):
        t=s.fe[1][0].m[0].copy(); ny,nx=t.shape[:2]; c=np.clip(t[...,:3],0,255); L=c.mean(2); a0,a1=int(.088*nx),int(.922*nx); top=np.zeros(nx); bot=np.zeros(nx)
        for x in range(a0,a1):
            col=cv2.GaussianBlur(L[:,max(0,x-2):x+3].mean(1).astype(np.float32)[:,None],(1,5),0)[:,0]; dk=np.where(col[int(.2*ny):int(.85*ny)]<88)[0]+int(.2*ny)
            if len(dk)<5: top[x]=bot[x]=np.nan; continue
            bot[x]=dk[-1]; k=int(.02*ny)+np.argmax(np.diff(col[int(.02*ny):int(.2*ny)])); top[x]=k
        X=np.arange(a0,a1); g=np.isfinite(bot[a0:a1]); pb=np.polyfit(X[g],bot[a0:a1][g],1); rb=bot[a0:a1]-np.polyval(pb,X); rb=np.where(np.isfinite(rb),rb,0); g2=np.abs(rb)<14; pb=np.polyfit(X[g2],bot[a0:a1][g2],1); rb=np.where(g2,bot[a0:a1]-np.polyval(pb,X),0); pt=np.polyfit(X,np.where(np.isfinite(top[a0:a1]),top[a0:a1],np.nanmedian(top[a0:a1])),1); rt=np.clip(np.nan_to_num(top[a0:a1]-np.polyval(pt,X)),-9,9)
        my,mx=np.mgrid[0:ny,0:nx].astype(np.float32); yb=np.polyval(pb,X); yt=np.polyval(pt,X); w=np.clip((my[:,a0:a1]-yt)/(yb-yt),0,1); sh=rt*(1-w)+rb*w; fall=np.clip((ny-my[:,a0:a1])/(ny*.16),0,1); my[:,a0:a1]+=(sh*fall).astype(np.float32); c=cv2.remap(t,mx,my,cv2.INTER_CUBIC,borderMode=cv2.BORDER_REPLICATE); al=np.full((ny,nx),255,np.float32); al[:,a0:a1]=np.clip((my[:,a0:a1]*0+np.mgrid[0:ny,0:a1-a0][0]-(yt-1))*255,0,255); al=cv2.GaussianBlur(al,(0,0),.8); c[...,3]=al; r=np.random.default_rng(2); no=cv2.GaussianBlur(r.normal(0,1,(ny,nx)).astype(np.float32),(0,0),.8)*3.2; c[...,:3]=np.clip(crisp(np.clip(c[...,:3],0,255),.5,2.)+no[...,None],0,255); print('fence: straightened by up to %.1f px, board from %.0f to %.0f of %d'%(np.abs(rb).max(),yt.mean(),yb.mean(),ny))
        for k in (0,1): F1,L_,R_,a,h=s.fe[k]; s.fe[k]=(Flat(c.copy(),(L_+R_)/2,a,F1.w,h),L_,R_,a,h)
    def relief(s):
        F_=s.f; t=F_.m[0]; h,w=t.shape[:2]; al=t[...,3]/255; L=(t[...,:3].mean(2)/np.maximum(al,.05)); g=12; gh,gw=h//g,w//g; a_=cv2.resize(al,(gw,gh),interpolation=cv2.INTER_AREA); l_=cv2.resize(L*(al>.3),(gw,gh),interpolation=cv2.INTER_AREA); m_=cv2.GaussianBlur((a_>.3).astype(np.float32),(0,0),3.); l_=cv2.GaussianBlur(l_,(0,0),3.)/np.maximum(m_,.1); l2=cv2.GaussianBlur(l_,(0,0),11.); u=((np.arange(gw)+.5)/gw-.5)*F_.w; v=F_.h-F_.h0-(np.arange(gh)+.5)/gh*F_.h; U,V=np.meshgrid(u,v)
        d=3.8*np.clip(1-(U/9.5)**2-((V-3.5)/11.)**2,0,1)+np.clip((l_-l2)/45.,-1.1,1.1)*np.clip(m_,0,1)*1.1; d=cv2.GaussianBlur(d.astype(np.float32),(0,0),1.2); s.fU,s.fV,s.fD=U,V,d; s.fok=cv2.dilate((a_>.01).astype(np.uint8),np.ones((3,3),np.uint8))>0; px_,py_=np.meshgrid((np.arange(gw)+.5)*g,(np.arange(gh)+.5)*g); s.fUV=np.stack([px_,py_],-1).astype(np.float32)
    def drawfire(s,o,zb,C,R,f,w,h,turn):
        v=s.fP-C; a0=s.fa; t=np.array([v[1],-v[0],0])/np.hypot(v[0],v[1]); a=(1-turn)*a0+turn*t; a/=np.linalg.norm(a); n=np.array([a[1],-a[0],0]); n=-n if n@v>0 else n; X=(s.fP+a*s.fU[...,None]+np.array([0,0,1.])*s.fV[...,None]+n*s.fD[...,None]).astype(np.float32); zz,ub,vb=draw(X,s.fok,s.fUV,C,R,f,w,h,jump=3.); T=s.f.m; k=max(1,T[0].shape[1]/max(1.,f*w/W*s.f.w/max(1.,abs(v@R[2])))); l=int(np.clip(np.floor(np.log2(k)+.35),0,len(T)-1)); t=T[l]; c=cv2.remap(t,ub/2**l,vb/2**l,cv2.INTER_LINEAR,borderValue=0); vis=cv2.GaussianBlur(((zz>0)&(zz*1.12>=zb)).astype(np.float32),(3,3),0)[...,None]; al=c[...,3:]/255*vis; return o*(1-al)+c[...,:3]*vis
    def foe(s):
        q=np.load('projects/edit04/cl/st_foe.npz'); x0,y0,x1,y1=q['box']; s.eP=street(1943,1262); z=px(s.eP)[2]; m=z/(2*F6); w,h=(x1-x0)*m,(y1-y0)*m/RY; h0=(y1-1262)*m/RY; dx=((x0+x1)/2-1943)*m; s.ea=R6[0]*[1,1,0]; s.ea/=np.linalg.norm(s.ea); s.edx=dx; bt=q['body'].copy(); aa=bt[...,3].astype(np.float32)/255; sf=cv2.GaussianBlur(aa,(0,0),9); gx=np.clip(aa-np.roll(sf,-22,1),0,1)*aa; gx=cv2.GaussianBlur(gx,(0,0),5)*aa; bt[...,:3]=np.clip(bt[...,:3].astype(np.float32)*1.04+gx[...,None]*np.float32([22,62,105]),0,255); s.body=Flat(bt,s.eP+s.ea*dx,s.ea,w,h,h0); s.blood=Flat(q['blood'],s.eP+s.ea*dx,s.ea,w,h,h0)
    def fence(s):
        f,_=dz4(cv2.imread('projects/edit04/tmp/live4k_648.png')); s.fe=[]
        for bl,br,top in (((1838,1166),(2284,1143),(1836,1019)),((1196,1192),(1686,1170),(1192,1043))):
            L,R_=street(*bl,C8,R8,F8),street(*br,C8,R8,F8); a=R_-L; l=np.linalg.norm(a); a/=l; lo,hi=0.,3.
            for _ in range(30): h=(lo+hi)/2; y=px(L+[0,0,h],C8,R8,F8)[1]; lo,hi=(h,hi) if y>top[1] else (lo,h)
            res=220; nx,ny=int(l*res),int(h*res); u,v=np.meshgrid((np.arange(nx)+.5)/res,h-(np.arange(ny)+.5)/res); p=px(L+a*u[...,None]+np.array([0,0,1.])*v[...,None],C8,R8,F8); c=cv2.remap(f,(p[...,0]-.5).astype(np.float32),(p[...,1]-.5).astype(np.float32),cv2.INTER_CUBIC); mg=(c[...,0].astype(int)-c[...,1]>60)&(c[...,2].astype(int)-c[...,1]>50); c=cv2.inpaint(c,cv2.dilate(mg.astype(np.uint8),np.ones((9,9))),5,cv2.INPAINT_TELEA); c=crisp(crisp(c,.6,4),.6,4); dk=c.max(2)<95;  t_=int(.46*ny); a0,a1=int(.70*nx),int(.915*nx); src=c[:t_,2*a0-a1:a0][:,::-1].copy(); wm=np.ones((t_,a1-a0),np.float32); wm[:,:25]*=np.linspace(0,1,25); wm[:,-25:]*=np.linspace(1,0,25); wm[-25:]*=np.linspace(1,0,25)[:,None]; c[:t_,a0:a1]=c[:t_,a0:a1]*(1-wm[...,None])+src*wm[...,None] if len(s.fe)==0 else c[:t_,a0:a1]; al=np.full(c.shape[:2],255,np.uint8); s.fe.append((Flat(np.dstack([c,al]),(L+R_)/2,a,l,h),L,R_,a,h)); tx=np.dstack([c,al]); print('fence',L.round(2),R_.round(2),'height %.2f'%h)
    def bits(s):
        """drops of the real blood round the head, dark pieces of the real explosion in front of it: points that hang still"""
        r=np.random.default_rng(11); s.B_=[]; hd=s.eP+np.array([0,0,1.15]); sh=(s.eP-C6); sh/=np.linalg.norm(sh); al=s.blood.m[0][...,3]; T=[]
        for k in range(14):
            n=64; y,x=np.mgrid[0:n,0:n]; a=np.arctan2(y-31.5,x-31.5); d=np.hypot(y-31.5,x-31.5); rr=20+5*np.sin(2*a+r.uniform(0,6))*r.uniform(.2,1)+3*np.sin(3*a+r.uniform(0,6))+2*np.sin(5*a+r.uniform(0,6)); m=np.clip((rr-d)/1.6,0,1); li=np.clip(1-np.hypot(x-24,y-22)/34,0,1)**2; c=np.zeros((n,n,4),np.float32); c[...,:3]=np.float32([14,6,112])+li[...,None]*np.float32([30,26,70]); c[...,3]=m*240; T.append(c)
        for i in range(130):
            u=r.normal(0,1,3); u[2]=abs(u[2])*.75; u/=np.linalg.norm(u); q=hd+sh*r.uniform(-.25,.9)*[1,1,.2]+u*r.uniform(.12,1.)**1.3*r.choice([1.,1.6]); sz=r.uniform(.006,.017)*(1.7 if r.uniform()<.12 else 1); s.B_.append((q,sz,T[r.integers(len(T))],'b',(q-hd)/max(np.linalg.norm(q-hd),1e-6),r.uniform(1.3,3.4)))
        # stones and embers thrown out by the blast
        D=[]
        for k in range(12):
            n=64; y,x=np.mgrid[0:n,0:n]; an=np.sort(r.uniform(0,2*np.pi,r.integers(5,8))); pt=np.stack([32+np.cos(an)*r.uniform(14,28,len(an)),32+np.sin(an)*r.uniform(12,26,len(an))],-1); m=np.zeros((n*4,n*4),np.uint8); cv2.fillPoly(m,[np.int32(pt*4)],255); m=cv2.resize(m,(n,n),interpolation=cv2.INTER_AREA)/255.; no=cv2.GaussianBlur(r.normal(0,1,(n,n)).astype(np.float32),(0,0),3)*22; lit=np.clip(((x-32)*.8-(y-32)*.5)/26.,-1,1); c=np.zeros((n,n,4),np.float32); c[...,:3]=np.float32([30,30,34])+no[...,None]+np.clip(lit,0,1)[...,None]**1.5*np.float32([30,95,190]); c[...,3]=m*255; D.append(np.clip(c,0,255).astype(np.float32))
        for i in range(85):
            e=r.uniform(-1,1)*8.5; dd=r.uniform(2.,20.)**1.0; n_=-np.array([s.fa[1],-s.fa[0],0]); n_=n_ if n_@(C6-s.fP)>0 else -n_; q=s.fP+s.fa*e*(1+dd/14.)+n_*dd+np.array([0,0,1.])*np.clip(r.gamma(3.,1.35)*(1-dd/40.),.25,11.); 
            if np.linalg.norm(q-(s.eP+[0,0,1]))<2.2: continue
            s.B_.append((q,r.uniform(.05,.16)*(1.7 if r.uniform()<.14 else 1),D[r.integers(len(D))],'d',None,1.))
        g=np.zeros((32,32,4),np.float32); y,x=np.mgrid[0:32,0:32]; d=np.hypot(x-15.5,y-15.5); 
        for i in range(120):
            e=r.uniform(-1,1)*9.; dd=r.uniform(.3,1.)**2*15.; n_=-np.array([s.fa[1],-s.fa[0],0]); n_=n_ if n_@(C6-s.fP)>0 else -n_; s.B_.append((s.fP+s.fa*e*(1+dd/12.)+n_*dd+np.array([0,0,1.])*r.uniform(.2,9.)*(1-dd/50.),r.uniform(.012,.034),None,'e',None,1.))
    def drawbits(s,o,zb,C,R,f,w,h,amount=1.):
        k=w/W
        for q,sz,t,kd,di,lg in sorted(s.B_,key=lambda b:-float((b[0]-C)@R[2])):
            p=R@(q-C)
            if p[2]<.35: continue
            x,y=w/2+f*k*p[0]/p[2],h/2+f*k*RY*p[1]/p[2]; rw=max(f*k*sz/p[2],.0); rh=rw*RY
            if not(-60<x<w+60 and -60<y<h+60): continue
            xi,yi=int(np.clip(x,0,w-1)),int(np.clip(y,0,h-1))
            if zb[yi,xi]*.97>1/p[2]: continue
            if kd=='e':
                R_=max(rw*3.2,1.6); x0,x1,y0,y1=int(x-R_*2),int(x+R_*2)+2,int(y-R_*2),int(y+R_*2)+2; x0,y0=max(x0,0),max(y0,0); x1,y1=min(x1,w),min(y1,h)
                if x1<=x0 or y1<=y0: continue
                yy,xx=np.mgrid[y0:y1,x0:x1]; g=np.exp(-((xx-x)**2+(yy-y)**2)/(R_*.55)**2)*min(1,(rw*3.2/1.6)**2+.25); o[y0:y1,x0:x1]+=g[...,None]*np.float32([70,170,255])*amount; continue
            a=min(1.,rw/.55)*amount; rw=max(rw,.7); rh=max(rh,.8); n=t.shape[0]; 
            lv=t
            while lv.shape[0]>2.6*max(rw,rh) and lv.shape[0]>8: lv=cv2.resize(lv,None,fx=.5,fy=.5,interpolation=cv2.INTER_AREA)
            m=lv.shape[0]; sx,sy=2*rw*1.45/m,2*rh*1.45/m; x0,x1,y0,y1=max(0,int(x-rw*1.5)-1),min(w,int(x+rw*1.5)+3),max(0,int(y-rh*1.5)-1),min(h,int(y+rh*1.5)+3)
            if x1<=x0 or y1<=y0: continue
            M=np.float32([[sx,0,x-rw*1.45-x0],[0,sy,y-rh*1.45-y0]])
            if di is not None:
                v2=R@(di-(q-C)/p[2]*0); ang=np.arctan2(v2[1]*RY,v2[0]); st=1+(lg-1)*min(1.,np.hypot(v2[0],v2[1])); ca,sa=np.cos(ang),np.sin(ang); A_=np.array([[ca,-sa],[sa,ca]])@np.diag([sx*st,sx/np.sqrt(st)]); g_=int(max(2,rw*1.5*st))+2; x0,x1,y0,y1=max(0,int(x-g_)),min(w,int(x+g_)+1),max(0,int(y-g_)),min(h,int(y+g_)+1); o_=np.array([x-x0,y-y0])-A_@np.array([m/2-.5,m/2-.5]); M=np.float32(np.c_[A_,o_])
                if x1<=x0 or y1<=y0: continue
            c=cv2.warpAffine(np.dstack([lv[...,:3]*lv[...,3:]/255,lv[...,3]]),M,(x1-x0,y1-y0),flags=cv2.INTER_LINEAR); al=c[...,3:]/255*a; o[y0:y1,x0:x1]=o[y0:y1,x0:x1]*(1-al)+c[...,:3]*a
        return o
    def view(s,C,R,f,w=W,h=H,turn=1.,light=1.,bits=1.):
        k=w/W; u,t=np.meshgrid((np.arange(w)+.5-w/2)/(f*k),(np.arange(h)+.5-h/2)/(f*k*RY)); D=u[...,None]*R[0]+t[...,None]*R[1]+R[2]; hc=C[2]-ZS; iz=np.where(D[...,2]<-1e-5,-D[...,2]/hc,0).astype(np.float32); z=1/np.maximum(iz,1e-4); X=C[0]+D[...,0]*z; Y=C[1]+D[...,1]*z; foot=np.sqrt(z*z*z/(f*k)**2/max(hc,.05))*GS; lv=np.clip(np.log2(np.maximum(foot,1e-3)),0,len(s.G)-1.001); o=np.zeros((h,w,3),np.float32); mx=(X-X0)*GS; my=(Y1-Y)*GS
        for i in range(len(s.G)):
            wt=np.clip(1-np.abs(lv-i),0,1).astype(np.float32)
            if wt.max()<=0: continue
            o+=cv2.remap(s.G[i],(mx/2**i-.5).astype(np.float32),(my/2**i-.5).astype(np.float32),cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE).astype(np.float32)*wt[...,None]
        gm=(iz>1/90.); yw=np.arctan2(D[...,0],D[...,1]); pt_=np.arctan2(D[...,2],np.hypot(D[...,0],D[...,1])); bg=cv2.remap(s.B,((yw-s.YA)*s.RES-.5).astype(np.float32),((s.PB-pt_)*s.RES*RY-.5).astype(np.float32),cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE).astype(np.float32); fx,fy=X-s.fP[0],Y-s.fP[1]; al_=fx*s.fa[0]+fy*s.fa[1]; ac=fx*s.fa[1]-fy*s.fa[0]; dq=np.sqrt(np.maximum(np.abs(al_)-6.,0)**2+ac**2); li=(1/(1+(dq/7.)**2)).astype(np.float32); gl=np.exp(-np.maximum(dq-1,0)/3.2).astype(np.float32); o=o*(1+li[...,None]*np.float32([.1,.75,1.75])*light)+(li[...,None]**2*np.float32([10,48,105])+gl[...,None]*np.float32([20,70,120]))*light; sd=np.exp(-((X-s.eP[0]-.1)**2+(Y-s.eP[1]-.05)**2)/.42**2).astype(np.float32); o*=1-.55*sd[...,None]
        far=np.clip((np.hypot(X-C8[0],Y-C8[1])-30.)/18.,0,1); far=(far*far*(3-2*far)*np.clip((np.degrees(np.arctan2(X-C8[0],Y-C8[1]))-6.)/6.,0,1)*.85*turn_(turn)).astype(np.float32)[...,None]; o=o*(1-far)+np.float32([128,104,86])*far; zb=iz*gm; o[~gm]=bg[~gm]
        for X_,ok,U,T,j in ((s.XB,s.OB,s.UB,s.B,1.3),(s.XA,s.OA,s.UA,s.A,1.22)):
            zz,ub,vb=draw(X_,ok,U,C,R,f,w,h,jump=j); c=cv2.remap(T,ub,vb,cv2.INTER_LINEAR); m=(zz>0)&((zz>zb*1.0) if T is s.B else (zz>zb*.93)); q=m.astype(np.float32); q=np.minimum(q,np.clip(cv2.GaussianBlur(q,(0,0),1.3)*2-.9,0,1))[...,None]; o=o*(1-q)+c*q; zb=np.where(m,np.maximum(zz,zb*(T is s.A)),zb)
        s.z=zb; side=lambda P,a0,tn:(lambda v:(1-tn)*a0+tn*np.array([v[1],-v[0],0])/np.hypot(v[0],v[1]))((P-C))
        s.g['R'].draw(o,zb,C,R,f,w,h); o0=o.copy(); o=s.drawfire(o,zb,C,R,f,w,h,turn*.65); df=np.clip(cv2.resize(o-o0,(w//4,h//4),interpolation=cv2.INTER_AREA),0,None); hot=np.clip(cv2.resize(o,(w//4,h//4),interpolation=cv2.INTER_AREA)[...,2:]/255-.55,0,1)*np.clip(df[...,2:]/60,0,1); hl=hot*np.float32([70,150,255]); gw=cv2.GaussianBlur(hl,(0,0),9*k)+.8*cv2.GaussianBlur(hl,(0,0),30*k); gw=cv2.resize(gw,(w,h),interpolation=cv2.INTER_LINEAR)*.42*light; o=255-(255-np.clip(o,0,255))*(1-np.clip(gw,0,255)/255); s.g['L'].draw(o,zb,C,R,f,w,h,push=.03)
        for F_,L,R_,a,hh in s.fe:
            F_.draw(o,zb,C,R,f,w,h,push=.02)
        e=side(s.eP,s.ea,turn); e/=np.linalg.norm(e)
        for F_ in (s.blood,s.body): F_.draw(o,zb,C,R,f,w,h,a=e,P=s.eP+e*s.edx,test=False)
        if bits>0: o=s.drawbits(o,np.maximum(zb*0,np.where(np.zeros_like(zb)>0,zb,zb)),C,R,f,w,h,bits)
        return o
if __name__=='__main__':
    S_=Scene(); O=[]
    for a in sys.argv[3:]:
        v=[float(t) for t in a.split(',')]; C=np.array([v[0],v[1],v[2]+ZS]); o=S_.view(C if v[2]<6.6 else C6,look(v[3],v[4]) if v[2]<6.6 else R6,v[5],1280,720,v[6] if len(v)>6 else 1.); o=np.clip(o,0,255).astype(np.uint8); cv2.putText(o,a,(10,30),0,.7,(0,255,255),2); O.append(o)
    while len(O)%2: O.append(O[0]*0)
    cv2.imwrite(sys.argv[2],np.vstack([np.hstack(O[i:i+2]) for i in range(0,len(O),2)]),[1,88])
    cv2.imwrite('projects/edit04/tmp/fe.png',np.vstack([cv2.resize(F_[0].m[0][...,:3],(1300,345)) for F_ in S_.fe]))
