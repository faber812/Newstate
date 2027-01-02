"""The iron roof of the fourth kill laid flat: median of many frames, interface and the man left out, holes filled along the ridge.  python rooftex.py -> cl/rooftex.npz (T texture, GS px/m, origin), tmp/rooftex.jpg"""
import sys,cv2,numpy as np; sys.path[:0]=['projects/edit04','.']
from place import Place,RY
from wallgeo import live4k
q=np.load('projects/edit04/cl/roof.npz'); N_,C_=q['n'],q['c']; EA=np.cross(N_,[0,0,1.]); EA/=np.linalg.norm(EA); EB=np.cross(N_,EA); EB/=np.linalg.norm(EB); EB*=-np.sign(EB[2])   # EA along the ridge, EB down the slope
GS=200; A0,A1,B0,B1=-6.,10.5,-3.2,6.4
def main():
    P=Place('r4'); hud=np.load('projects/edit04/cl/tc_plain.npz'); T=hud['T'].astype(np.float32); bad=cv2.dilate((T<.9).astype(np.uint8),np.ones((9,9),np.uint8)); bad[60:95,1180:1260]=1; bad[440:580,120:620]=1; bad[640:740,600:1320]=1
    a,b=np.meshgrid(A0+(np.arange(int((A1-A0)*GS))+.5)/GS,B0+(np.arange(int((B1-B0)*GS))+.5)/GS); X=C_+a[...,None]*EA+b[...,None]*EB; L=[];M=[]
    for k in (1742,1753,1764,1779,1792,1806,1820):
        C,R,f=P.cam(k); q=(X-C)@R.T; z=np.maximum(q[...,2],1e-3); u=(960+f*q[...,0]/z).astype(np.float32); v=(540+f*RY*q[...,1]/z).astype(np.float32); im=live4k(k); c=cv2.remap(im,u*2+.5,v*2+.5,cv2.INTER_AREA if False else cv2.INTER_LINEAR); m=(q[...,2]>.4)&(u>3)&(u<1916)&(v>3)&(v<1076)&(cv2.remap(bad,u,v,cv2.INTER_NEAREST)==0); man=((u-820)/230)**2+((v-880)/360)**2<1; m&=~man; g=f*2/z*np.abs(((X-C)/np.linalg.norm(X-C,axis=-1,keepdims=True))@N_)   # picture pixels per metre
        m&=g>70; L.append(c.astype(np.float32)); M.append(np.where(m,np.clip(g/300,.05,1.5),0).astype(np.float32)); print(k,'seen %.2f'%m.mean(),end=' ',flush=True)
    L=np.stack(L); M=np.stack(M); ref=None
    # best-resolved pictures first, outliers against the median thrown out
    med=np.nanmedian(np.where(M[...,None]>0,L,np.nan)[:,::4,::4],0); med=cv2.resize(np.nan_to_num(med,nan=0).astype(np.float32),(a.shape[1],a.shape[0])); d=np.abs(cv2.blur(L.mean(-1).transpose(1,2,0),(9,9))-cv2.blur(med.mean(-1),(9,9))[...,None]).transpose(2,0,1); w=M**3*(d<16); W=w.sum(0); O=(L*w[...,None]).sum(0)/np.maximum(W,1e-6)[...,None]; ok=W>1e-4
    # holes: the same wave of the iron further along the ridge; the rest from its edges
    am=a[0]; pane=(a>2.15)&(b<1.45)&(b>-2.1); ok=cv2.morphologyEx(ok.astype(np.uint8),cv2.MORPH_ERODE,np.ones((3,3),np.uint8))>0; iron=(b>-2.18)&~pane; kn=ok&iron; kn&=~((O[...,1]>O[...,2]*1.02)&(b<1.9)); O=np.where(kn[...,None]|~iron[...,None],O,0); per=39.3*GS/220
    for n in [x*y for x in range(1,64) for y in (1,-1)]:
        d=int(round(n*per)); 
        if kn[iron].all(): break
        if abs(d)>=O.shape[1]: continue
        sh=np.roll(O,-d,1); sk=np.roll(kn,-d,1); 
        if d>0: sk[:,-d:]=False
        else: sk[:,:-d]=False
        new=iron&~kn&sk; O[new]=sh[new]; kn|=new
    O=np.clip(O,0,255).astype(np.uint8); rest=(~kn&iron)|(~ok&~iron); sm=cv2.inpaint(cv2.resize(O,None,fx=.5,fy=.5,interpolation=cv2.INTER_AREA),cv2.dilate(cv2.resize(rest.astype(np.uint8),(O.shape[1]//2,O.shape[0]//2),interpolation=cv2.INTER_NEAREST),np.ones((3,3),np.uint8)),5,cv2.INPAINT_TELEA); O=np.where(rest[...,None],cv2.resize(sm,(O.shape[1],O.shape[0])),O).astype(np.float32); ok=np.ones_like(ok)
    np.savez('projects/edit04/cl/rooftex.npz',T=np.clip(O,0,255).astype(np.uint8),ok=ok,box=np.array([A0,A1,B0,B1,GS]),EA=EA,EB=EB); v=np.clip(O,0,255).astype(np.uint8); v[~ok]=(90,0,90); cv2.imwrite('projects/edit04/tmp/rooftex.jpg',cv2.resize(v,None,fx=.5,fy=.5,interpolation=cv2.INTER_AREA),[1,90]); print('\nknown %.2f'%ok.mean())
if __name__=='__main__': main()
