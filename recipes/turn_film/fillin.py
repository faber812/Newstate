"""The hidden places of the cleaned frames: first from other frames through the solved camera, the rest from texture around.  python fillin.py A|B a b step [show]  -> cl/<A|B>/w_fffff.png (with the player), g_fffff.png (without him)"""
import sys,os,glob,cv2,numpy as np; sys.path[:0]=['projects/edit04','.']
from donor import Scene
from pm import patch,smooth,one
NM={'A':('r4',(6,10,14,18,24,30,38,48,60,80)),'B':('b5',(3,5,7,9,12,15,18,22,26,30,36,42,48,54))}
def rdp(nm,t,k,f=1): return cv2.imread(f'projects/edit04/cl/{nm}/{t}_{k:05d}.png',f)
def extra(u,p,b):
    """the charm and the sight that stick out beside his back: dark or very colourful pieces that touch him"""
    x,y,w,h=cv2.boundingRect((p>127).astype(np.uint8)); z=np.zeros_like(p); z[y+90:y+420,max(x-90,0):x+w+30]=1; v=cv2.cvtColor(u,cv2.COLOR_BGR2HSV); near=cv2.dilate((p>127).astype(np.uint8),np.ones((51,51),np.uint8)); ref=cv2.medianBlur(u,31); d=np.abs(u.astype(int)-ref).sum(-1); c=((((v[...,2]<62)|((v[...,1]>165)&(v[...,2]>120)&((v[...,0]>135)|((v[...,0]>20)&(v[...,0]<34))))))&(z>0)&(near>0)&(b<127)).astype(np.uint8)
    c=cv2.morphologyEx(cv2.morphologyEx(c,cv2.MORPH_CLOSE,np.ones((9,9),np.uint8)),cv2.MORPH_OPEN,np.ones((5,5),np.uint8)); a=((c>0)|(p>127)).astype(np.uint8); n,l,st,_=cv2.connectedComponentsWithStats(cv2.dilate(a,np.ones((3,3),np.uint8))); k=l[(p>127)]; k=np.bincount(k).argmax(); q=((l==k)&(a>0)).astype(np.uint8); q[:, :max(x-75,0)]=0; q|=(p>127).astype(np.uint8)
    return (cv2.morphologyEx(q,cv2.MORPH_CLOSE,np.ones((7,7),np.uint8))*255).astype(np.uint8)
class Fill:
    def __init__(s,nm): s.nm=nm; s.S=Scene(NM[nm][0]); s.have=sorted(int(os.path.basename(f)[2:7]) for f in glob.glob(f'projects/edit04/cl/{nm}/p_*.png')); s.c={}
    def get(s,k):
        if k not in s.c:
            u,b,p=rdp(s.nm,'u',k),rdp(s.nm,'b',k,0),rdp(s.nm,'p',k,0); p=extra(u,p,b); P=cv2.dilate((p>127).astype(np.uint8),cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(23,23))); hid=((b>100)|(P>0)).astype(np.uint8); hid[:3]=1; hid[-3:]=1; hid[:,:3]=1; hid[:,-3:]=1
            if len(s.c)>36: s.c.pop(next(iter(s.c)))
            s.c[k]=(u,(b>100).astype(np.uint8)+(b>200).astype(np.uint8),(p>127).astype(np.uint8),P,cv2.dilate(hid,np.ones((5,5),np.uint8)))
        return s.c[k]
    def run(s,k):
        u,b,p,P,_=s.get(k); need=((b>0)|(P>0)); inv=s.S.z(k).copy(); inv=smooth(inv[...,None].repeat(3,-1),need.astype(np.uint8))[...,0]; out=u.astype(np.float32); left=need.copy(); left0=left.sum()
        ds=sorted([d for d in s.have if d!=k],key=lambda d:min((abs(abs(d-k)-o) for o in NM[s.nm][1]))+abs(d-k)*.04); ds=[d for d in ds if 3<=abs(d-k)<=90][:16]; ds=sorted(ds,key=lambda d:abs(d-k))
        y0,x0=np.where(need); bb=slice(max(y0.min()-4,0),y0.max()+5),slice(max(x0.min()-4,0),x0.max()+5)
        for d in ds:
            if left.sum()<.02*left0: break
            uu,vv,zz=s.S.to(k,d,inv); du,db,dp,dP,hid=s.get(d); h=cv2.remap(hid.astype(np.float32),uu,vv,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,borderValue=1.); zi=cv2.remap(s.S.z(d),uu,vv,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,borderValue=9.); ok=left&(h<.02)&(zz>.3)&(zi<1.3/np.maximum(zz,.1)+.006)
            ok=cv2.morphologyEx(ok.astype(np.uint8),cv2.MORPH_OPEN,np.ones((3,3),np.uint8))>0
            if ok.sum()<60: continue
            q=cv2.remap(du,uu,vv,cv2.INTER_LINEAR).astype(np.float32); out[ok]=q[ok]; left&=~ok
        rest=left.astype(np.uint8); g=patch(out,rest,70,40) if rest.any() else out
        # the player: his own holes only from his own clothes
        hole=((b>1)&(p>0)).astype(np.uint8); me=u.astype(np.float32); x,y,w,h=cv2.boundingRect(p); q=slice(max(y-8,0),min(y+h+8,1080)),slice(max(x-8,0),min(x+w+8,1920)); c=me[q]; blk=((cv2.erode(p[q],np.ones((7,7),np.uint8))==0)|(hole[q]>0)).astype(np.uint8); cs=smooth(c,blk); thin=cv2.morphologyEx(hole[q],cv2.MORPH_OPEN,np.ones((41,41),np.uint8)); thin=cv2.dilate(thin,np.ones((45,45),np.uint8))&hole[q]; cs=np.where(thin[...,None]>0,cv2.GaussianBlur(cs,(0,0),9)*.82,cs); r=cs; me[q]=np.where(hole[q][...,None]>0,r,c)
        a=cv2.GaussianBlur(p.astype(np.float32),(0,0),1.)[...,None]; wth=g*(1-a)+me*a; return np.clip(wth,0,255).astype(np.uint8),np.clip(g,0,255).astype(np.uint8),left.sum()/max(left0,1)
def coat(c,cs,blk,hole):
    """folds of the same coat: fine detail of the visible part, mirrored into the hole, over the smooth colour"""
    d=c-cv2.GaussianBlur(cs,(0,0),6); d[blk>0]=0; h,w=blk.shape; n,l,st,_=cv2.connectedComponentsWithStats(hole); o=cs.copy()
    free=(blk==0).astype(np.float32); D=d; F=free
    for i in range(1,n):
        x,y,ww,hh,_=st[i]; acc=np.zeros((hh,ww,3),np.float32); wt=np.zeros((hh,ww),np.float32)
        for dx,dy,fl in ((ww,0,1),(-ww,0,1),(0,-hh,0),(0,hh,0),(ww//2,-hh//2,1),(-ww//2,-hh//2,1),(0,-hh//2,1)):
            X,Y=np.meshgrid(np.arange(x,x+ww)+dx,np.arange(y,y+hh)+dy); X=X[:,::-1] if fl else X; ok=(X>=0)&(X<w)&(Y>=0)&(Y<h); X=np.clip(X,0,w-1); Y=np.clip(Y,0,h-1); f=F[Y,X]*ok*(wt<.5); acc+=D[Y,X]*f[...,None]; wt+=f
        o[y:y+hh,x:x+ww]+=acc*.8
    return o
if __name__=='__main__':
    nm=sys.argv[1]; F=Fill(nm); O=[]
    for r in sys.argv[2:]:
        if r=='show': continue
        a,b,st=map(int,r.split(':'))
        for k in range(a,b,st):
            if k not in F.have: print('no',k); continue
            w,g,l=F.run(k); cv2.imwrite(f'projects/edit04/cl/{nm}/w_{k:05d}.png',w,[cv2.IMWRITE_PNG_COMPRESSION,1]); cv2.imwrite(f'projects/edit04/cl/{nm}/g_{k:05d}.png',g,[cv2.IMWRITE_PNG_COMPRESSION,1]); print(k,'left %.3f'%l,end='  ',flush=True)
            if 'show' in sys.argv: O.append(np.hstack([w,g]))
    if O: cv2.imwrite(f'projects/edit04/tmp/fill_{nm}.jpg',cv2.resize(np.vstack(O),None,fx=.6,fy=.6,interpolation=cv2.INTER_AREA),[1,90])
