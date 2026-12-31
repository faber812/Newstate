"""Repairs after the critic.  python crit.py man | block | own7"""
import sys,os; sys.path[:0]=['projects/ny27','.']; from kills import *; from bar import unblock
def man():
    """kill 4: the man sinks and rolls away, his outline follows him by colour: dark, blue or red against yellow-green grass"""
    Q=[1566,1570,1574,1578,1580,1584,1590,1596,1602]; X=[1040,1042,1073,1135,1167,1215,1375,1590,1690]; Y=[463,440,463,454,462,509,560,610,720]; O=[]
    for q in range(1566,1604):
        if not os.path.exists(f'{T}guardm_b4/{q:05d}.png'): print('no old outline',q); continue
        f=orig(q).astype(np.float32); f=cv2.GaussianBlur(f,(0,0),1.4); r,g,b=f[...,0],f[...,1],f[...,2]; m=f.max(-1); h=smooth(b-g*.93,-4,7)*(1-smooth(m,150,190)); red=smooth(r-1.32*g,4,18)*smooth(r,42,66); a=np.maximum(np.maximum(h,red),1-smooth(m,24,40)).astype(np.float32)
        cx,cy=np.interp(q,Q,X),np.interp(q,Q,Y); w=np.interp(q,[1566,1584,1590,1596,1602],[120,135,165,235,260]); y,x=np.mgrid[0:H,0:W]; e=np.hypot((x-cx)/w,(y-cy)/(w*.95 if q<1596 else w*.8)); a*=(1-smooth(e,.86,1.))
        a=cv2.morphologyEx(a.astype(np.float32),cv2.MORPH_OPEN,np.ones((5,5))); a=cv2.morphologyEx(a,cv2.MORPH_CLOSE,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(25,25))); n,l,s,_=cv2.connectedComponentsWithStats((a>.45).astype(np.uint8)); keep=[i for i in range(1,n) if s[i,4]>900]; a*=np.isin(l,keep) if keep else 0; a=cv2.dilate(a.astype(np.float32),np.ones((5,5)))
        old=cv2.imread(f'{T}guardm_b4/{q:05d}.png',0); u=float(smooth(q,1565,1568)); g0=cv2.resize(a,(old.shape[1],old.shape[0]),interpolation=cv2.INTER_AREA)*255; cv2.imwrite(f'{T}guardm/{q:05d}.png',np.clip(old*(1-u)+g0*u,0,255).astype(np.uint8))
        if q in Q: f=np.ascontiguousarray(orig(q)[...,::-1]).astype(np.uint8); c,_=cv2.findContours((a>.5).astype(np.uint8),0,1); cv2.drawContours(f,c,-1,(0,0,255),4); f=cv2.resize(f[150:1000,700:1900],(850,602),interpolation=cv2.INTER_AREA); cv2.putText(f,str(q),(8,24),0,.7,(0,255,255),2); O.append(f)
    cv2.imwrite(T+'v1.jpg',np.vstack([np.hstack(O[i:i+3]) for i in range(0,9,3)]),[1,88])
def block():
    """last kill: the game's red, yellow and white flashing block is a flat colour laid over the picture. It is measured at its upper edge and taken off"""
    S={}; y0,y1=755,880; rd=lambda q:cv2.imread(f'{T}clean_b4/{q:05d}.png')[...,::-1].astype(np.float32)
    med=lambda a,n:np.stack([cv2.GaussianBlur(cv2.medianBlur(np.repeat(a[None,:,c],3,0).astype(np.float32),5),(0,0),1)[1] for c in range(a.shape[1])],-1)
    def runmed(a,n=61): p=np.pad(a,((n//2,n//2),(0,0)),'edge'); return np.median(np.lib.stride_tricks.sliding_window_view(p,n,axis=0),-1)
    edge=lambda f:(f[y0+5:y0+15].mean(0),f[y0-15:y0-5].mean(0))
    R=[]
    for q in (4034,4035,4036,4037,4038): i,o=edge(rd(q)); R.append((i.mean(-1)+2)/(o.mean(-1)+2))
    k=np.clip(runmed(np.median(R,0)[:,None])[:,0],.3,1.); k=cv2.GaussianBlur(k[None].astype(np.float32),(0,0),14)[0]; k[:640]=1; print('dark left over',[round(float(k[x]),2) for x in range(640,1400,60)])
    ym=np.zeros(H,np.float32); ym[y0:y1]=1; O=[]; A={}
    for q in range(4028,4048):
        f=rd(q); i,o=edge(f); add=runmed(i-o*k[:,None],71); add=np.stack([cv2.GaussianBlur(add[:,c][None].astype(np.float32),(0,0),10)[0] for c in range(3)],-1); add[:640]=0; add=np.maximum(add,0) if q>=4040 or q<4034 else add*0; A[q]=add
        g=(f-add[None]*ym[:,None,None])/(1-(1-k)[None,:,None]*ym[:,None,None]); d=float(smooth(q,4043,4047)); dark=f-add[None]*ym[:,None,None]; g=(g*(1-d)+dark*d).clip(0,255); cv2.imwrite(f'{T}clean/{q:05d}.png',np.rint(g)[...,::-1].astype(np.uint8),[cv2.IMWRITE_PNG_COMPRESSION,1])
        if q in (4028,4029,4030,4032,4036,4040,4041,4042,4043,4044,4045,4046): a=np.vstack([f[690:900,600:1330],g[690:900,600:1330]])[...,::-1]; a=np.ascontiguousarray(a).clip(0,255).astype(np.uint8); cv2.putText(a,f'{q} add {add[950].round().astype(int).tolist()}',(6,20),0,.6,(0,255,255),2); O.append(a)
    np.savez(T+'block10.npz',q=np.array(sorted(A)),add=np.array([A[q] for q in sorted(A)]),k=k); cv2.imwrite(T+'v2.jpg',np.vstack([np.hstack(O[i:i+4]) for i in range(0,12,4)]),[1,88])
def block2():
    """the same, measured from one frame to the next in rows where nothing else changes"""
    rd=lambda q:cv2.imread(f'{T}clean_b4/{q:05d}.png')[...,::-1].astype(np.float32); F={q:rd(q) for q in range(4028,4050)}; gs=lambda a,n=9:np.stack([cv2.GaussianBlur(cv2.medianBlur(np.repeat(a[None,:,c],3,0).astype(np.float32),5),(0,0),n)[1] for c in range(a.shape[1])],-1)
    d=F[4042]-F[4041]; ym=np.median(d[740:900,1030:1190].mean(-1),1); ym=(ym/np.median(ym[25:85])).clip(0,1); a=np.where(ym>.5)[0]; print('rows',740+a[0],740+a[-1],np.round(ym[12:18],2),np.round(ym[135:145],2)); Y=np.zeros(H,np.float32); Y[740+a[0]:740+a[-1]+1]=1.; e=740+a[0],740+a[-1]
    for y in (e[0]-1,e[1]+1): Y[y]=max(float(ym[y-740]),0)
    def chain(up):
        def D1(q):
            d=F[q]-F[q+1]; r=slice(840,874) if not up else slice(758,772) if q>=4041 else slice(760,826); v=np.median(d[r],0)
            if up: x=np.arange(W); ok=~((x>900)&(x<1022)); v=np.stack([np.interp(x,x[ok],v[ok,c]) for c in range(3)],-1)
            return gs(v,12 if up else 7)
        D={q:D1(q) for q in range(4028,4049)}; A={4039:np.zeros((W,3),np.float32),4048:np.zeros((W,3),np.float32)}
        for q in range(4038,4027,-1): A[q]=A[q+1]+D[q]
        for q in range(4034,4039): A[q]=A[q]*0
        for q in range(4033,4027,-1): A[q]=A[q+1]+D[q]
        for q in range(4040,4048): A[q]=A[q-1]-D[q-1]
        c=A[4047]-D[4047]; print('left over after the chain',np.round(c[[760,820,900,1000,1100,1180]].mean(-1),1))
        for q in range(4040,4048): A[q]=A[q]-c*(q-4039)/9.
        for q in A: A[q][:600]=0; A[q][1400:]=0
        return A
    A,B=chain(1),chain(0); sh=A[4042].mean(-1); sh=cv2.GaussianBlur(sh[None].astype(np.float32),(0,0),14)[0]; sh=np.maximum(sh,0)/sh[800:900].mean(); ok=np.r_[760:900,1030:1075]      # one shape for all colours
    M={q:A[q].copy() for q in (4028,4029)}
    for q in A: A[q]=sh[:,None]*np.median(A[q][ok]/sh[ok,None],0)[None] if not 4034<=q<=4039 and q!=4048 else A[q]*0
    for q in M:                                               # the block is still growing to the right here: never more than what was measured
        m=np.maximum(cv2.GaussianBlur(M[q][:,0][None].astype(np.float32),(0,0),16)[0],0); f=np.clip(m/np.maximum(A[q][:,0],1),0,1); f[:940]=1; f[940:]=np.minimum.accumulate(f[940:]); f=cv2.GaussianBlur(f[None].astype(np.float32),(0,0),10)[0]; A[q]=np.maximum(A[q],0)*f[:,None]; print(q,'reaches',[round(float(f[x]),2) for x in (900,1000,1060,1100,1140,1180,1220)])
    al=np.clip(A[4042].mean(-1)/250.,0,.6); al=cv2.GaussianBlur(al[None].astype(np.float32),(0,0),12)[0]; print('strength',[round(float(al[x]),2) for x in range(640,1400,60)]); print({q:A[q][[820,960,1100]].round().astype(int).tolist() for q in (4028,4030,4036,4042,4046)}); np.savez(T+'block10.npz',q=np.array(sorted(A)),add=np.array([A[q] for q in sorted(A)]),low=np.array([B[q] for q in sorted(A)]),al=al,Y=Y); O=[]
    for q in range(4028,4048):
        g=unblock(F[q],q); cv2.imwrite(f'{T}clean/{q:05d}.png',np.rint(g)[...,::-1].astype(np.uint8),[cv2.IMWRITE_PNG_COMPRESSION,1])
        if q in (4028,4030,4032,4036,4040,4041,4042,4043,4044,4045,4046,4047): a=np.vstack([F[q][690:900,600:1330],g[690:900,600:1330]])[...,::-1]; a=np.ascontiguousarray(a).clip(0,255).astype(np.uint8); cv2.putText(a,f'{q}',(6,20),0,.6,(0,255,255),2); O.append(a)
    cv2.imwrite(T+'v2.jpg',np.vstack([np.hstack(O[i:i+4]) for i in range(0,12,4)]),[1,88])
    import glob
    M=[]
    for p in sorted(glob.glob(f'{T}mid/k10_*.png')):
        q=int(p[-10:-4])/100
        if q<4048:
            b=p.replace('/mid/','/mid10_b4/'); os.makedirs(os.path.dirname(b),exist_ok=True)
            if not os.path.exists(b): os.rename(p,b)
            cv2.imwrite(p,np.rint(unblock(cv2.imread(b)[...,::-1].astype(np.float32),q))[...,::-1].astype(np.uint8),[cv2.IMWRITE_PNG_COMPRESSION,1]); M.append(q)
    print('in-between pictures repaired',len(M))
if __name__=='__main__': globals()[sys.argv[1]]()
