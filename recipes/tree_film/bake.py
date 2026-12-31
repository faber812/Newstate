"""Light of the bulbs, the sky and the moon worked out once on a 1 cm grid round the tree -> tmp/bake.npz (atlases for tree.py)"""
import numpy as np,numba as nb,json,time
P='projects/ny27/tmp/'; G=np.load(P+'fir.npz'); I=np.load(P+'inst.npz'); S=json.load(open(P+'scene.json')); NX,NZ=192,224; O=np.array([-.96,-.96,0.]); t0=time.time()
@nb.njit(cache=True)
def splat(D,V,M,v,lim):
    for i in range(len(V)):
        x,y,z=V[i]; a=(M[0,0]*x+M[0,1]*y+M[0,2]*z+M[0,3]+.96)*100; b=(M[1,0]*x+M[1,1]*y+M[1,2]*z+M[1,3]+.96)*100; c=(M[2,0]*x+M[2,1]*y+M[2,2]*z+M[2,3])*100
        if 0<=a<NX and 0<=b<NX and 0<=c<NZ: D[int(a),int(b),int(c)]=min(D[int(a),int(b),int(c)]+v,lim)
D=np.zeros((NX,NX,NZ),np.float32); N={k:G[f'nv{k}'].reshape(-1,9,3) for k in range(5)}; Q={k:np.concatenate([n[:,4],n[:,7]]).astype(np.float64) for k,n in N.items()}; W={k:G[f'wv{k}'][::3].astype(np.float64) for k in range(5)}
for k,M in zip(I['k'],I['M']): s=np.linalg.norm(M[:3,0]); splat(D,Q[int(k)],M,.075*s*s,1.2); splat(D,W[int(k)],M,.5*s,4.)
near=D>0
for ax in range(3): near=near|np.roll(near,1,ax)|np.roll(near,-1,ax)
g=np.stack(np.meshgrid(np.arange(NX),np.arange(NX),np.arange(NZ),indexing='ij'),-1)*.01+.005+O
for x,y,z,R in S['balls']: D[((g-[x,y,z])**2).sum(-1)<(R-.006)**2]=6.
r=np.hypot(g[...,0],g[...,1]); D[r<.045]=6.; del g
@nb.njit(cache=True,parallel=True,fastmath=True)
def light(D,near,B,grp,RG,pw):
    V=np.zeros((4,NX,NX,NZ,3),np.float32)
    for i in nb.prange(NX):
        for j in range(NX):
            for k in range(NZ):
                if not near[i,j,k]: continue
                px,py,pz=i*.01+.005-.96,j*.01+.005-.96,k*.01+.005
                for b in range(len(B)):
                    dx,dy,dz=B[b,0]-px,B[b,1]-py,B[b,2]-pz; d2=dx*dx+dy*dy+dz*dz
                    rg=RG if grp[b]<3 else 2.2
                    if d2>rg*rg: continue
                    d=np.sqrt(d2)+1e-6; ux,uy,uz=dx/d,dy/d,dz/d; n=int((d-.022)*100); tau=0.
                    for q in range(n):
                        s=.016+q*.01; a=int((px+ux*s+.96)*100); c=int((py+uy*s+.96)*100); e=int((pz+uz*s)*100)
                        if 0<=a<NX and 0<=c<NX and 0<=e<NZ: tau+=D[a,c,e]
                        if tau>5.: break
                    if tau>5.: continue
                    w=1-d2/(rg*rg); f=np.exp(-tau)*w*w*pw[b]/(d2+.00035); V[grp[b],i,j,k,0]+=f*ux; V[grp[b],i,j,k,1]+=f*uy; V[grp[b],i,j,k,2]+=f*uz
    return V
@nb.njit(cache=True,parallel=True,fastmath=True)
def sky(D,near,U,wt,ml):
    A=np.zeros((NX,NX,NZ,3),np.float32)
    for i in nb.prange(NX):
        for j in range(NX):
            for k in range(NZ):
                if not near[i,j,k]: continue
                s=0.; w=0.; m=0.
                for u in range(len(U)+1):
                    v=U[u] if u<len(U) else ml; tau=0.
                    for q in range(38):
                        t=.02+q*.016; a=int(i+.5+v[0]*t*100); c=int(j+.5+v[1]*t*100); e=int(k+.5+v[2]*t*100)
                        if not(0<=a<NX and 0<=c<NX and 0<=e<NZ): break
                        tau+=D[a,c,e]*1.6
                        if tau>5.: break
                    if u<len(U): s+=np.exp(-tau)*wt[u]; w+=wt[u]
                    else: m=np.exp(-tau)
                A[i,j,k,0]=s/w; A[i,j,k,1]=m
    return A
B=np.array(S['bulbs']); grp=np.arange(len(B))%3; B=np.concatenate([B,np.array(S['num'])]); grp=np.r_[grp,np.full(len(S['num']),3)]; pw=np.where(grp==3,.0036,.0021); n=34; k=np.arange(n)+.5; z=1-k/n*.92; ph=k*2.39996; U=np.stack([np.sqrt(1-z*z)*np.cos(ph),np.sqrt(1-z*z)*np.sin(ph),z],1); ML=np.array(json.load(open(P+'scene.json'))['moon'])
V=light(D,near,B,grp,.60,pw); print('bulbs %.0fs'%(time.time()-t0)); A=sky(D,near,U,.4+z,ML); print('sky %.0fs'%(time.time()-t0),'cells',int(near.sum()))
# fill the empty cells next to filled ones so that the lookup between cells does not darken
def fill(X):
    w=near.astype(np.float32); Y=X.copy(); s=np.zeros_like(X); c=np.zeros_like(w)
    for ax in range(3):
        for d in (1,-1): s+=np.roll(X,d,ax); c+=np.roll(w,d,ax)
    m=(~near)&(c>0); Y[m]=s[m]/c[m][...,None]; return Y
def atlas(X):
    T=np.zeros((14*NX,16*NX,4),np.float32); T[...,3]=1
    for k in range(NZ): c,r=k%16,k//16; T[r*NX:(r+1)*NX,c*NX:(c+1)*NX,:3]=X[:,:,k].transpose(1,0,2)
    return T
# the ground: 8 x 8 m at 2 cm
@nb.njit(cache=True,parallel=True,fastmath=True)
def ground(D,B,grp,n,h,ml,pw):
    V=np.zeros((5,n,n,4),np.float32)
    for j in nb.prange(n):
        for i in range(n):
            px,py,pz=(i+.5)*h-n*h/2,(j+.5)*h-n*h/2,.05
            for b in range(len(B)):
                dx,dy,dz=B[b,0]-px,B[b,1]-py,B[b,2]-pz; d2=dx*dx+dy*dy+dz*dz; d=np.sqrt(d2); ux,uy,uz=dx/d,dy/d,dz/d; tau=0.
                for q in range(int((d-.02)*50)):
                    s=.02+q*.02; a=int((px+ux*s+.96)*100); c=int((py+uy*s+.96)*100); e=int((pz+uz*s)*100)
                    if 0<=a<NX and 0<=c<NX and 0<=e<NZ: tau+=D[a,c,e]*2
                    if tau>5.: break
                if tau>5.: continue
                f=np.exp(-tau)*pw[b]/(d2+.0004); V[grp[b],j,i,0]+=f*ux; V[grp[b],j,i,1]+=f*uy; V[grp[b],j,i,2]+=f*uz
            tau=0.
            for q in range(150):
                s=.02+q*.02; a=int((px+ml[0]*s+.96)*100); c=int((py+ml[1]*s+.96)*100); e=int((pz+ml[2]*s)*100)
                if 0<=a<NX and 0<=c<NX and 0<=e<NZ: tau+=D[a,c,e]*2
            V[4,j,i,1]=np.exp(-tau); r=np.sqrt(px*px+py*py); V[4,j,i,0]=1-.8*np.exp(-r*r/.35)
    return V
GR=ground(D,B,grp,400,.02,ML,pw); GR[...,3]=1; print('ground %.0fs'%(time.time()-t0))
np.savez(P+'bake.npz',gA=atlas(fill(V[0])),gB=atlas(fill(V[1])),gC=atlas(fill(V[2])),gD=atlas(fill(V[3])),amb=atlas(fill(A)),gr=GR); print('done %.0fs'%(time.time()-t0),'mean light',[round(float(np.linalg.norm(V[q][near],axis=-1).mean()),3) for q in range(4)])
