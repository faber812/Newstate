"""lens of the on-foot camera from the seams of many frames at once: fx, fy, cy; per frame yaw, pitch, x, y, height"""
import sys,json; sys.path[:0]=['projects/bad05','.']
from tile3 import *
from scipy.optimize import least_squares
def wl(u,v,p,K):
    fx,fy,qx,qy=K; yaw,pitch,cx,cy,h=p; x=(u-qx)/fx; y=(v-qy)/fy; c,s=np.cos(pitch),np.sin(pitch); Yc=c-y*s; Zc=y*c+s; cw,sw=np.cos(yaw),np.sin(yaw); t=h/np.where(Zc>1e-4,Zc,1e-4); return cx+(x*cw+Yc*sw)*t,cy+(-x*sw+Yc*cw)*t,t
def init(L,l,K):
    fx,fy,qx,qy=K; p1,ok,s=vp(L,l,box=lambda q:-500<q[1]<540 and -1500<q[0]<3000,it=4000); pitch=np.arctan(-(p1[1]-qy)/fy); yaw=-np.arctan((p1[0]-qx)/fx*np.cos(pitch)); q=np.array([yaw,pitch,0,0,1.]); X0,Y0,t0=wl(L[:,0],L[:,1],q,K); X1,Y1,t1=wl(L[:,2],L[:,3],q,K); dx,dy=X1-X0,Y1-Y0; a=(np.abs(dx)<.1*np.abs(dy))&(t0<5)&(t1<5); b=(np.abs(dy)<.1*np.abs(dx))&(t0<5)&(t1<5); w=l*np.exp(-(t0+t1)/5.); T=np.arange(.33,.58,.001); S=[]
    for o,u in ((a,(X0+X1)/2),(b,(Y0+Y1)/2)): z=(w[o][:,None]*np.exp(2j*np.pi*u[o][:,None]/T)).sum(0)+.5*(w[o][:,None]*np.exp(2j*np.pi*u[o][:,None]/T*2)).sum(0)*0; S.append((np.abs(z)/max(w[o].sum(),1e-6),np.angle(z)/(2*np.pi)))
    A,B=S[0][0],S[1][0]; best=(0,)
    for i in range(len(T)):
        for j in range(len(T)):
            if abs(T[j]/T[i]-1)<.08 and A[i]+B[j]>best[0]: best=(A[i]+B[j],i,j)
    _,i,j=best; t=np.sqrt(T[i]*T[j]); N=[]
    for o,u,th,ph in ((a,(X0+X1)/2,T[i],S[0][1][i]),(b,(Y0+Y1)/2,T[j],S[1][1][j])): v=u/th-ph; n=np.round(v); q=np.flatnonzero(o&(np.abs(v-n)<.16)); N.append((q,n[q]))
    (ia,na),(ib,nb)=N; return np.array([yaw,pitch,-S[0][1][i],-S[1][1][j],1/t]),(T[i],T[j],round(A[i],2),round(B[j],2)),(ia,ib,na,nb,np.r_[t0[ia],t1[ia],t0[ib],t1[ib]]/t)
DL=[.055]     # half width of a thick seam, in tiles
def snap(v,even):
    """what of v is left after the nearest seam edge: thick seams (even numbers) have two edges"""
    n=np.round(v); r=v-n; d=DL[0]; th=(np.abs(n)%2==0)==even; o=np.where(th,np.where(r>d/2,d,np.where(r<-d/2,-d,0)),0.); return n+o
def res(L,l,p,K,far,N=None,par=(True,True)):
    X0,Y0,t0=wl(L[:,0],L[:,1],p,K); X1,Y1,t1=wl(L[:,2],L[:,3],p,K)
    if N is None: dx,dy=X1-X0,Y1-Y0; o=(t0<far)&(t1<far)&(t0>0)&(t1>0); ia=np.flatnonzero((np.abs(dx)<.16*np.abs(dy))&o); ib=np.flatnonzero((np.abs(dy)<.16*np.abs(dx))&o); N=(ia,ib,snap((X0+X1)/2,par[0])[ia],snap((Y0+Y1)/2,par[1])[ib],np.r_[t0[ia],t1[ia],t0[ib],t1[ib]])
    ia,ib,na,nb,t=N; r=np.r_[X0[ia]-na,X1[ia]-na,Y0[ib]-nb,Y1[ib]-nb]*985./t; w=np.sqrt(np.r_[l[ia],l[ia],l[ib],l[ib]]/40.); return r*w,N
def one(L,l,p,K,far=13.,par=(True,True),it=8,c=2.,lens=False):
    """one frame: assign the seams, move the camera, again"""
    p=np.array(p,float); xs=np.array([.01,.01,.1,.1,.1])
    for n in range(it):
        N=res(L,l,p,K,far,None,par)[1]
        if len(N[0])<4 or len(N[1])<4: break
        r=least_squares(lambda a:res(L,l,a,K,far,N)[0],p,loss='cauchy',f_scale=c*(3 if n<2 else 1),x_scale=xs,diff_step=1e-6,max_nfev=30); d=np.abs(r.x-p).max(); p=r.x
        if d<1e-6: break
    r=np.abs(res(L,l,p,K,far,None,par)[0]); return p,np.median(r),(r<2).mean(),np.minimum(r,6).mean()
def img(X,Y,Z,p,K):
    fx,fy,qx,qy=K; yaw,pitch,cx,cy,h=p; dx,dy=X-cx,Y-cy; cw,sw=np.cos(yaw),np.sin(yaw); a=dx*cw-dy*sw; b=dx*sw+dy*cw; c,s=np.cos(pitch),np.sin(pitch); u=Z-h; f=b*c-u*s; q=b*s+u*c; g=np.where(f>.02,f,np.nan); return qx+fx*a/g,qy-fy*q/g,g
def draw2(f,p,K,far=16):
    f=f.copy()
    for ax in (0,1):
        for n in range(-17,18):
            q=n+np.round(p[2+ax]); a=np.linspace(-18,18,900)+p[3-ax]; X,Y=(np.full_like(a,q),a) if ax==0 else (a,np.full_like(a,q)); u,v,z=img(X,Y,0.,p,K); i=np.flatnonzero(np.isfinite(u)&(z>.6)&(z<far))
            if len(i)<2: continue
            pts=np.stack([u[i],v[i]],1)
            for s in np.split(np.arange(len(i)),np.flatnonzero(np.diff(i)>1)+1):
                if len(s)>1: cv2.polylines(f,[np.round(np.clip(pts[s],-9000,9000)*8).astype(np.int32).reshape(-1,1,2)],False,(0,255,255) if int(q)%2==0 else (0,230,0),1,cv2.LINE_AA,3)
    return f
if __name__=='__main__':
    KS=list(map(int,sys.argv[1:])); K=np.array([985.,985*RY,960.,540.]); D=[]
    for k in KS:
        f=[x for _,x in rd(k,k+1,1,1920,1080)][0]; L,l=lines(f,floorm(k),24); p,i,N0=init(L,l,K); D.append([k,L,l,p,f,N0]); print(k,len(L),'T',np.round(i,3),np.degrees(p[:2]).round(2),p[2:].round(3),flush=True)
    for far,c in ((0,8.),(0,4.),(9.,4.),(11.,3.),(13.,2.),(13.,1.5),(15.,1.5)):
        NN=[res(d[1],d[2],d[3],K,far)[1] if far else d[5] for d in D]
        def fun(z): kk=np.array([z[0]*1000,z[1]*1000,960.,z[2]*1000]); return np.concatenate([res(D[i][1],D[i][2],z[3+5*i:8+5*i],kk,far,NN[i])[0] for i in range(len(D))])
        z=np.r_[K[0]/1000,K[1]/1000,K[3]/1000,np.concatenate([d[3] for d in D])]; r=least_squares(fun,z,loss='cauchy',f_scale=c,x_scale='jac',max_nfev=40); z=r.x; K=np.array([z[0]*1000,z[1]*1000,960.,z[2]*1000])
        for i in range(len(D)): D[i][3]=z[3+5*i:8+5*i]
        a=np.abs(fun(z)); print('far',far,'lens',K.round(1),'fy/fx %.3f'%(K[1]/K[0]),'median %.2f'%np.median(a),'share under 3: %.2f'%(a<3).mean(),flush=True)
    for d in D: print(d[0],np.degrees(d[3][:2]).round(2),d[3][2:].round(3))
    O=[draw2(d[4],d[3],K) for d in D[:4]]; cv2.imwrite(P+'tmp/dbg.jpg',cv2.resize(np.vstack([np.hstack(O[i:i+2]) for i in range(0,len(O)//2*2,2)]),None,fx=.667,fy=.667,interpolation=cv2.INTER_AREA),[1,90])
    json.dump(dict(K=K.tolist(),p={str(d[0]):d[3].tolist() for d in D}),open(P+'trk/tilelens.json','w'))
