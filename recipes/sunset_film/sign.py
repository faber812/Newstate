"""The words that stand in the school yard during the descent (source frames 58..206). Called by at.py: put(l,q,hud) -> light picture with the sign in it"""
import sys; sys.path[:0]=['projects/ny27/at']; from base import *; import math; from letters import Face,solid,fine,frost; from studio.raster import Scene
z=np.load('projects/ny27/at/t/pose.npz'); _ok=z['k']<=196; K_,C_,P_,Y_=z['k'][_ok],z['C'][_ok],z['P'][_ok],z['Y'][_ok]
from scipy.interpolate import CubicSpline
_2=np.load('projects/ny27/at/t/pose2.npz'); _n=(_2['k']>196)&(_2['k']<=203); K_=np.r_[K_,_2['k'][_n],204,205]; _f=_2['R'][_n][:,2]; _e=lambda a,b,ex=1:np.concatenate([a,b,[b[-1]+(b[-1]-b[-2])*ex,b[-1]+2*(b[-1]-b[-2])*ex]]); C_=_e(C_,_2['C'][_n]); P_=_e(P_,-np.arcsin(_f[:,2])); Y_=_e(Y_,np.arctan2(_f[:,0],_f[:,1]))
_c=[CubicSpline(K_,C_[:,j]) for j in range(3)]; _p,_y=CubicSpline(K_,P_),CubicSpline(K_,Y_)
def R_(p,y): f=np.array([math.sin(y)*math.cos(p),math.cos(y)*math.cos(p),-math.sin(p)]); r=np.array([math.cos(y),-math.sin(y),0.]); return np.stack([r,np.cross(f,r),f]).astype(np.float32)
def cam(q): q=min(max(q,K_[0]),K_[-1]); return np.array([float(c(q)) for c in _c],np.float32),R_(float(_p(q)),float(_y(q))),990.,1210.,960.,540.
FO='projects/ny27/lab/fonts/Archivo.ttf'
X0,YL,LW=66.,73.,60.                                                 # the row starts at y=YL and runs towards -y
def build():
    F=Face(FO,wght=900,wdth=80); a,wa=F.line('LAST SUNSET',.03); b,wb=F.line('OF 2026',.03); ha,hb=LW/wa,LW/wb; gap=.16*ha; RED=(.60,.040,.028); A=solid(b,hb,0,0,3.2,RED,snow=.75,seed=2); B=solid(a,ha,0,hb+gap+.8,3.2,RED,snow=.6,seed=3); print('letters %.1f m and %.1f m tall'%(ha,hb))
    v,n,c=[np.concatenate([A[i],B[i]]) for i in range(3)]; keep=n[:,0,2]>-.9; v,n,c=fine(v[keep],n[keep],c[keep],.75); c=frost(v,n,c,(hb+gap*.5,hb+gap+.8+ha)); print(len(v),'triangles'); g=lambda p:np.stack([X0-p[...,2],YL-p[...,0],p[...,1]],-1); h=lambda p:np.stack([-p[...,2],-p[...,0],p[...,1]],-1); return g(v).astype(np.float32),h(n).astype(np.float32),c
CP=np.load('projects/ny27/at/t/canopy.npz'); SUN=(1.9,5.9,4.2); _S=None
def buttons(hud):
    """what of the interface really stands over the yard here"""
    m=np.zeros((H,W),np.float32); m[:,:980]=1; m[800:]=1
    for x0,y0,x1,y1 in ((600,8,1300,82),(925,88,1075,130),(1832,130,1905,372),(1670,5,1720,48)): m[y0:y1,x0:x1]=1
    h=hud*m
    for x,y,r in ((1738,580,31),(1087,497,31)): cv2.circle(h,(x,y),r,.8,-1,cv2.LINE_AA)
    return h
def put(l,q,hud,moments=None):
    global _S
    hud=buttons(hud)
    if moments is None:
        P=[]
        for e in (-.56,.56): C,R,fx,fy,cx,cy=cam(q+e); v=R@(np.array([X0,YL-LW*.4,9.])-C); P.append((cx+fx*v[0]/v[2],cy+fy*v[1]/v[2]))
        moments=int(min(max(math.hypot(P[1][0]-P[0][0],P[1][1]-P[0][1])/3.2,6),40))
    if _S is None:
        v,n,c=build(); s=Scene(W,H,sun=SUN,sun_rgb=(1.30,1.16,.92),sky_rgb=(.34,.38,.48),gnd_rgb=(.52,.46,.38),shadow=(4096,48.)); s.c0=np.float32([X0,YL-LW/2,8.]); lit=s.light(v,n,c,cam(120.)[0],bias=.45,back=.0); w=c[:,0].min(-1)>.7; free=s.light(v[w],n[w],c[w],cam(120.)[0],back=.0,cast=False); lit[w]=lit[w]*.25+free*.75; _S=(s,v,lit)
    s,v,lit=_S; C,R,fx,fy,cx,cy=cam(q); yy,xx=np.mgrid[0:H,0:W].astype(np.float32); d0=(xx+.5-cx)/fx; d1=(yy+.5-cy)/fy; dw=[d0*R[0,i]+d1*R[1,i]+R[2,i] for i in range(3)]; zs=np.where(dw[2]<-1e-3,-dw[2]/C[2],0).astype(np.float32); gx,gy=C[0]+dw[0]/np.maximum(zs,1e-6),C[1]+dw[1]/np.maximum(zs,1e-6)
    k=(8.4-C[2])/np.minimum(dw[2],-1e-3); rx,ry=C[0]+dw[0]*k,C[1]+dw[1]*k; k2=(11.5-C[2])/np.minimum(dw[2],-1e-3); ux,uy=C[0]+dw[0]*k2,C[1]+dw[1]*k2; roof=((rx<48.9)&(ry<31.4))|((ux>8.5)&(ux<42.6)&(uy>28.5)&(uy<54.5)); ground=((gx>47)&(gx<150)&~roof&(zs>0)).astype(np.float32)
    sh=cv2.resize(s.ground(zs,(C,R,fx,fy,cx,cy),step=2,bias=.3),(W,H),interpolation=cv2.INTER_LINEAR)
    dy=np.maximum(np.maximum(YL-LW-gy,gy-YL),0); dx=np.maximum(np.maximum(X0-gx,gx-X0-3.2),0); ao=1-.42*np.exp(-np.hypot(dx,dy)/1.6)
    l0=l; f=(1-ground)+ground*ao; m=(1-sh)*ground; l=l*(f[...,None]*(1-m[...,None]*(1-np.float32([.23,.29,.44]))))
    col,cov,_=s.frame([(v,lit)],[cam(q+((i+.5)/moments-.5)*1.12) for i in range(moments)],np.zeros((H,W),np.float32)); cp=CP['m'][min(max(int(round(q))-int(CP['a']),0),len(CP['m'])-1)].astype(np.float32)/255; cp=cv2.resize(cp,(W,H),interpolation=cv2.INTER_LINEAR); hud=np.maximum(hud,cp); o=l*(1-cov[...,None])+col; go=1-ss(q,202.6,204.4); hud=1-(1-hud)*go; return o*(1-hud[...,None])+l0*hud[...,None]
if __name__=='__main__':
    LUT=np.power(np.arange(256)/255.,2.2).astype(np.float32); O=[]
    for k in map(int,sys.argv[2:]):
        f=next(rd(k,k+1)); o=put(LUT[f],k,np.zeros((H,W),np.float32)); g=(np.clip(o,0,1)**(1/2.2)*255).astype(np.uint8)[...,::-1].copy(); cv2.putText(g,str(k),(8,30),0,1,(0,255,255),2); O.append(cv2.resize(g,(960,540),interpolation=cv2.INTER_AREA))
    while len(O)%2: O.append(O[0]*0)
    cv2.imwrite(sys.argv[1],np.vstack([np.hstack(O[i:i+2]) for i in range(0,len(O),2)]),[1,92])
