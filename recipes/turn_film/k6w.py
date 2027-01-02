"""Sixth kill: the places of the three buttons on the right.  The house behind them comes from neighbouring frames (the picture moves, the buttons do not), the dark near wall from its own surroundings.
python k6w.py part parts [show]   cl/K6/w_* -> cl/K6/v_*"""
import sys,cv2,numpy as np; sys.path[:0]=['projects/edit04','.']
from wash import E3
D='projects/edit04/cl/K6/'; G=lambda m,s: cv2.GaussianBlur(m.astype(np.float32),(0,0),s)
C=np.zeros((1080,1920),np.uint8)
for x,y,r in ((1630,452,56),(1630,508,38),(1739,578,54)): cv2.circle(C,(x,y),r,1,-1)
Q=np.zeros_like(C); Q[112:392,1822:1912]=1
RG=np.zeros_like(C); cv2.ellipse(RG,(1661,221),(57,68),0,0,360,1,10); cv2.line(RG,(1602,221),(1720,221),1,9); cv2.line(RG,(1661,150),(1661,292),1,9)
ROWS=[y for y in range(330,700) if not (392<=y<=640)]
def edge(w):
    """left border of the near wall, row by row; straight across the rows of the buttons"""
    g=G(w.astype(np.float32)@np.array([.114,.587,.299],np.float32),2.2); xs=[]; ys=[]
    for y in range(300,880,3):
        if 394<=y<=636: continue
        r=g[y,1180:1815]>84; run=np.convolve(r.astype(np.int32),np.ones(14,np.int32),'valid')==14; i=np.nonzero(run)[0]
        if len(i): xs.append(1180+i[-1]+14); ys.append(y)
    if len(xs)<20: return np.full(1080,1180.)
    xs=np.array(xs,float); ys=np.array(ys,float); m=np.array([np.median(xs[max(0,j-3):j+4]) for j in range(len(xs))]); return np.interp(np.arange(1080),ys,m)
def load(k): return cv2.imread(D+f'w_{k:05d}.png')
if __name__=='__main__':
    i,n=int(sys.argv[1]),int(sys.argv[2]); W={}; B={}; H={}
    def get(k):
        if k not in W: W[k]=load(k); B[k]=edge(W[k]); H[k]=np.load(D+f'H_{k:05d}.npy')
        return W[k],B[k],H[k]
    K=list(range(2724,2831)); K=K[len(K)*i//n:len(K)*(i+1)//n]; X=np.arange(1920)[None]
    for k in K:
        w,b,h=get(k); x=w.astype(np.float32); wall=(X>b[:,None]-2); far=(C>0)&~wall; out=x.copy()
        left=0
        if far.sum()>30 and k<2748:
            r0,r1,c0,c1=380,660,1440,1920; st=[]; T=np.array([[1,0,-c0],[0,1,-r0],[0,0,1.]])
            for d in (0,4,-4,7,-7,10,-10,13,-13,16,-16):
                j=k+d
                if not 2724<=j<2746: continue
                wj,bj,hj=get(j); M=T@h@np.linalg.inv(hj) if d else T; ok=((C==0)&(X<bj[:,None]-6)).astype(np.float32); ok=cv2.erode(ok,E3(5)); q=cv2.warpPerspective(wj,M,(c1-c0,r1-r0),flags=cv2.INTER_CUBIC).astype(np.float32); v=cv2.warpPerspective(ok,M,(c1-c0,r1-r0)); q[v<.99]=np.nan; st.append(q)
            with np.errstate(all='ignore'):
                import warnings; warnings.simplefilter('ignore'); med=np.nanmedian(np.stack(st),0)
            cc=np.arange(c0,c1)[None].repeat(r1-r0,0)<1688
            for sh in (44,60,80,30,110,20):
                m=np.isnan(med[...,0]); q=np.where(cc[...,None],np.roll(med,-sh,1),np.roll(med,sh,1)); med[m]=q[m]
            m=(np.isnan(med[...,0])&far[r0:r1,c0:c1]).astype(np.uint8)
            if m.any(): z=np.where(np.isnan(med),0,med); z=np.where((X[0,c0:c1][None,:,None]>b[r0:r1,None,None]-4)&(m[...,None]==0),x[r0:r1,c0:c1],z); z=cv2.inpaint(np.clip(z,0,255).astype(np.uint8),m,5,cv2.INPAINT_TELEA).astype(np.float32); med[m>0]=z[m>0]
            m=np.isnan(med[...,0]); left=int((m&far[r0:r1,c0:c1]).sum()); med[m]=x[r0:r1,c0:c1][m]; f=np.zeros_like(x); f[r0:r1,c0:c1]=med; al=np.clip(G(cv2.dilate(far.astype(np.uint8),E3(5)),1.4)*1.3-.1,0,1)*(X<b[:,None]+2); al[:r0]=0; al[r1:]=0; out=out*(1-al[...,None])+f*al[...,None]
        C1=C.copy(); C1[:,1690:]=0; C2=C-C1; C3=np.zeros_like(C); cv2.ellipse(C3,(1448,985),(66,74),0,0,360,1,-1); cv2.ellipse(C3,(1355,972),(70,76),0,0,360,1,-1); C3[:,1180:1290]=0
        early=b[450]>1450
        for c,(dy,dx) in ((C1,(40,-130) if early else (0,130)),(C2,(128,0) if early else (-125,0)),(Q,(-285,0)),(C3,(190,0))):
            r=(c>0)&wall
            if r.sum()<30: continue
            sw=np.roll(wall&(C==0)&(Q==0),(dy,dx),(0,1)); s=np.roll(x,(dy,dx),(0,1)); a=np.clip(G(r,2.2)*1.6-.3,0,1)*wall; gd=((X>b[:,None]+16)&(C==0)&(Q==0)&(x[...,1]<100)); lo=G(x*gd[...,None],22)/np.maximum(G(gd,22),1e-3)[...,None]; ls=G(s*sw[...,None],22)/np.maximum(G(sw,22),1e-3)[...,None]; s=np.where(sw[...,None],np.minimum(s-ls+lo,lo+16),lo); out=out*(1-a[...,None])+np.clip(s,0,255)*a[...,None]
        if k>=2744:          # the sand at the bottom: no road texture where buttons and small print stood
            from k6b import hid,load as ld
            u,_,gn,_=ld(k); hh=hid(k,u,gn); hh[C3>0]=1; hh[:930]=0; hh[822:1050,724:896]=0; gk=cv2.dilate((cv2.imread(D+f'g_{k:05d}.png',0)>127).astype(np.uint8),E3(9)); vis=((hh==0)&(gk==0)&(X<b[:,None]-10)).astype(np.float32); vis[:850]=0; vis[822:1050,724:896]=0; br=(out@np.array([.114,.587,.299],np.float32)); vis*=(G(br,3)>150); acc=np.zeros_like(out); got=np.zeros((1080,1920),np.float32)
            for sg in (5,12,30): wv=G(vis,sg); t=np.clip(wv/.25,0,1)*(1-got); acc+=np.dstack([G(out[...,c]*vis,sg) for c in range(3)])/np.maximum(wv,1e-4)[...,None]*t[...,None]; got+=t
            a=np.clip(G(hh,1.6)*1.5-.2,0,1)*(gk==0)*(X<b[:,None]-1)*np.clip(got,0,1); out=out*(1-a[...,None])+(acc/np.maximum(got,1e-3)[...,None])*a[...,None]
        r=((RG>0)&(X>b[:,None]+10)).astype(np.uint8)          # the faint ring of the sight button on the dark wall
        if r.sum()>200: y0,y1,x0,x1=130,312,1580,1742; u8=np.clip(out,0,255).astype(np.uint8); out[y0:y1,x0:x1]=cv2.inpaint(u8[y0:y1,x0:x1],r[y0:y1,x0:x1],5,cv2.INPAINT_TELEA)
        cv2.imwrite(D+f'v_{k:05d}.png',np.clip(out,0,255).astype(np.uint8),[cv2.IMWRITE_PNG_COMPRESSION,1]); print(k,'wall from',int(b[450]),'house',int(far.sum()),'missing',left,flush=True)
