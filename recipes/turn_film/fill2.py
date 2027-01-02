"""Cleaned live frames: every pixel that the interface leaves visible stays as recorded, only the hidden ones are filled (the man from his own colours, the world from other frames, then from texture).
python fill2.py A|B part parts a:b:step ... [show]  -> cl/<A|B>/w_fffff.png"""
import sys,os,glob,cv2,numpy as np; sys.path[:0]=['projects/edit04','.']
from donor import Scene
from pm import patch,smooth,one
NM={'A':('r4',(6,10,14,18,24,30,38,48,60,80)),'B':('b5',(3,5,7,9,12,15,18,22,26,30,36,42,48,54))}
EL=lambda n:cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(n,n))
def rdp(nm,t,k,f=1): return cv2.imread(f'projects/edit04/cl/{nm}/{t}_{k:05d}.png',f)
def whole(u,p):
    """his cut-out with the hat and with what the caption cuts off between hat and back"""
    p=(p>127).astype(np.uint8); h=cv2.cvtColor(u,cv2.COLOR_BGR2HSV); r=(((h[...,0]<6)|(h[...,0]>172))&(h[...,1]>150)&(h[...,2]>110)).astype(np.uint8); r[:520]=0; r[790:]=0; r[:,:700]=0; r[:,1060:]=0; r=cv2.morphologyEx(r,cv2.MORPH_OPEN,EL(9)); n,l,st,c=cv2.connectedComponentsWithStats(r)
    if n>1:
        i=1+int(np.argmax(st[1:,4])); x,y=c[i]
        if st[i,4]>700:
            p|=cv2.dilate((l==i).astype(np.uint8),EL(25)); box=np.zeros_like(p); box[int(y)-10:800,max(int(x)-130,0):int(x)+130]=1; p|=cv2.morphologyEx(p,cv2.MORPH_CLOSE,np.ones((151,61),np.uint8))&box
    return p
class Fill:
    def __init__(s,nm): s.nm=nm; s.S=Scene(NM[nm][0]); s.have=sorted(int(os.path.basename(f)[2:7]) for f in glob.glob(f'projects/edit04/cl/{nm}/p_*.png')); s.c={}
    def get(s,k):
        if k not in s.c:
            u,b,p=rdp(s.nm,'u',k),rdp(s.nm,'b',k,0),rdp(s.nm,'p',k,0); p=whole(u,p)
            if s.nm=='B' and k<2646: p[np.load('projects/edit04/cl/heal2.npz')['d']>0]=0
            P=cv2.dilate(p,EL(31)); hid=((b>100)|(P>0)).astype(np.uint8); hid[:3]=1; hid[-3:]=1; hid[:,:3]=1; hid[:,-3:]=1
            if len(s.c)>40: s.c.pop(next(iter(s.c)))
            s.c[k]=(u,b,p,P,cv2.dilate(hid,np.ones((5,5),np.uint8)))
        return s.c[k]
    def run(s,k):
        u,b,p,P,_=s.get(k); B=cv2.dilate((b>100).astype(np.uint8),EL(3)); mine=(cv2.dilate((b>200).astype(np.uint8),EL(3))>0)&(p>0); need=(B>0)&(p==0); x=u.astype(np.float32); out=x.copy()
        if s.nm=='A':          # letters of the caption shine yellow on him while it comes in
            hv=cv2.cvtColor(u,cv2.COLOR_BGR2HSV); yl=((hv[...,0]>17)&(hv[...,0]<38)&(hv[...,1]>90)&(hv[...,2]>110)).astype(np.uint8); yl[:640]=0; yl[772:]=0; mine|=(cv2.dilate(yl,EL(15))>0)&(p>0)
        # what lies behind him must not be used as a distance for the world, nor his colours as its texture
        inv=smooth(s.S.z(k)[...,None].repeat(3,-1),(P>0).astype(np.uint8))[...,0]; left=need.copy(); n0=max(left.sum(),1)
        ds=sorted([d for d in s.have if d!=k],key=lambda d:min((abs(abs(d-k)-o) for o in NM[s.nm][1]))+abs(d-k)*.04); ds=sorted([d for d in ds if 3<=abs(d-k)<=90][:14],key=lambda d:abs(d-k))
        if s.nm=='B' and k<2646: ds=[d for d in (2646,2650,2656,2662,2666,2670,2674,2632,2628,k+4,k+9,k-6) if d in s.have and abs(d-k)>=3]          # the healing clock stands still: only later frames see behind it
        for d in ds:
            if left.sum()<.02*n0: break
            uu,vv,zz=s.S.to(k,d,inv); du,_,_,_,hid=s.get(d); h=cv2.remap(hid.astype(np.float32),uu,vv,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,borderValue=1.); zi=cv2.remap(s.S.z(d),uu,vv,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,borderValue=9.)
            ok=left&(h<.02)&(zz>.3)&(zi<1.3/np.maximum(zz,.1)+.006); ok=cv2.morphologyEx(ok.astype(np.uint8),cv2.MORPH_OPEN,np.ones((3,3),np.uint8))>0
            if ok.sum()<60: continue
            q=cv2.remap(du,uu,vv,cv2.INTER_LINEAR).astype(np.float32); out[ok]=q[ok]; left&=~ok
        rest=(left|mine).astype(np.uint8); src=out.copy()
        g=patch(src,((left)|(P>0)).astype(np.uint8),60,40) if left.any() else out; out=np.where(left[...,None],g,out)
        # him: the cloth of his own back, without the hat and without what stands beside him
        m=mine.astype(np.uint8); x0,y0,w,h=cv2.boundingRect(p); q=slice(max(y0-8,0),min(y0+h+8,1080)),slice(max(x0-8,0),min(x0+w+8,1920)); hsv=cv2.cvtColor(u,cv2.COLOR_BGR2HSV); no=((cv2.erode(p,EL(11))==0)|((hsv[...,2]>205)&(hsv[...,1]<70))).astype(np.uint8); no[:y0+185]=1; big=cv2.dilate(cv2.morphologyEx(m,cv2.MORPH_OPEN,np.ones((41,41),np.uint8)),np.ones((45,45),np.uint8))&m
        blk=((cv2.erode(p,np.ones((7,7),np.uint8))==0)|mine).astype(np.uint8); cs=smooth(x,blk); out=np.where(mine[...,None],cs,out)
        if big.any(): r=one(out[q].astype(np.float32),big[q],110,4,(no[q]>0).astype(np.uint8)&(big[q]==0).astype(np.uint8)); out[q]=np.where(big[q][...,None]>0,r*.92,out[q])
        return np.clip(out,0,255).astype(np.uint8),left.sum()/n0
if __name__=='__main__':
    nm=sys.argv[1]; i,n=int(sys.argv[2]),int(sys.argv[3]); F=Fill(nm); O=[]; K=[]
    for r in sys.argv[4:]:
        if r=='show': continue
        K+=list(range(*map(int,r.split(':'))))
    K=[k for k in K if k in F.have]; K=K[len(K)*i//n:len(K)*(i+1)//n]
    for k in K:
        if os.path.exists(f'projects/edit04/cl/{nm}/w_{k:05d}.png') and 'show' not in sys.argv: continue
        w,l=F.run(k); cv2.imwrite(f'projects/edit04/cl/{nm}/w_{k:05d}.png',w,[cv2.IMWRITE_PNG_COMPRESSION,1]); print(k,'left %.2f'%l,end='  ',flush=True)
        if 'show' in sys.argv: O.append(w)
    if O: cv2.imwrite(f'projects/edit04/tmp/fill_{nm}{i}.jpg',cv2.resize(np.hstack(O),None,fx=.55,fy=.55,interpolation=cv2.INTER_AREA),[1,90])
