"""His own hidden parts once more, over the filled world: neck behind the caption (only the letters are holes), back behind the small map.  python me2.py A|B part parts a:b:s ... [show]  w_ -> x_"""
import sys,os,glob,cv2,numpy as np; sys.path[:0]=['projects/edit04','.']
from pm import smooth,one
from fill2 import whole,EL,rdp
from sheet import rd
def hatc(u):
    h=cv2.cvtColor(u,cv2.COLOR_BGR2HSV); r=(((h[...,0]<6)|(h[...,0]>172))&(h[...,1]>150)&(h[...,2]>110)).astype(np.uint8); r[:520]=0; r[790:]=0; r[:,:700]=0; r[:,1060:]=0; r=cv2.morphologyEx(r,cv2.MORPH_OPEN,EL(9)); n,l,st,c=cv2.connectedComponentsWithStats(r); i=1+int(np.argmax(st[1:,4])); x,y,w,h_,a=st[i]; return x+w/2,y,w,(l==i).astype(np.uint8)          # middle and top edge of the hat
_D=[]
def donors():
    """the same man a second earlier, without a caption over his neck"""
    if not _D:
        for k in range(1834,1852,2):
            u,p=rdp('A','u',k),rdp('A','p',k,0)
            if u is None or p is None: continue
            p=whole(u,p); u=next(rd(k,k+1,1,1920,1080))[1]; _D.append((k,u,p,*hatc(u)))
    return _D
def neck(u,p,seen):
    """best fitting donor, laid over the hat and the shoulders of this frame -> picture, cut-out, misfit"""
    hx,hy,hw,_=hatc(u); best=None; a=cv2.GaussianBlur(u,(0,0),3).astype(np.float32); y0,y1,x0,x1=int(hy)-10,int(hy)+260,int(hx)-210,int(hx)+190; sel=(seen&(p>0))[y0:y1,x0:x1]
    for k,du,dp,dx,dy,dw,_ in donors():
        for sc in (.94,1.,1.06):
            for an in (-16,-8,0,8):
                sz=sc*np.clip(hw/dw,.85,1.18); M=cv2.getRotationMatrix2D((float(dx),float(dy)),an,float(sz)); M[0,2]+=hx-dx; M[1,2]+=hy-dy; T=np.array([[1,0,-x0],[0,1,-y0],[0,0,1.]])@np.vstack([M,[0,0,1]]); d=cv2.warpAffine(du,T[:2],(x1-x0,y1-y0),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE); q=cv2.warpAffine(dp,T[:2],(x1-x0,y1-y0),flags=cv2.INTER_LINEAR); e=np.abs(cv2.GaussianBlur(d,(0,0),3).astype(np.float32)-a[y0:y1,x0:x1]).mean(-1); v=e[sel].mean()+60*(q[sel]<1).mean()
                if best is None or v<best[0]: best=(v,k,sc,an,M.copy(),du,dp)
    v,k,sc,an,M,du,dp=best; return cv2.warpAffine(du,M,(1920,1080),flags=cv2.INTER_CUBIC,borderMode=cv2.BORDER_REPLICATE).astype(np.float32),cv2.warpAffine(dp.astype(np.float32),M,(1920,1080),flags=cv2.INTER_LINEAR),(round(float(v),1),k,sc,an)
def world(w,p,box):
    """the wall behind him next to the neck: its colours run in from both sides"""
    m=((cv2.dilate(p,EL(9))>0)).astype(np.uint8); o=w.astype(np.float32).copy(); ys=np.where(box.any(1))[0]; c=smooth(o[ys[0]-30:ys[-1]+30],m[ys[0]-30:ys[-1]+30]); o[ys[0]-30:ys[-1]+30]=c; return o
def him(nm,k,w):
    u,b,p=rdp(nm,'u',k),rdp(nm,'b',k,0),rdp(nm,'p',k,0); p=whole(u,p); x=u.astype(np.float32); hole=cv2.dilate((b>200).astype(np.uint8),EL(3)); hole[826:1046,728:892]=1
    if nm=='A' and k<1938:          # the caption comes in with a yellow glow: its letters' rows are lost
        q=np.zeros_like(p); q[676:732,600:1216]=1; hole|=q
    if nm=='B': hole[1012:1070]=1          # the black line with the phase of the zone
    hole&=p; out=w.astype(np.float32); inside=(p>0)&(hole==0)&(b<=200)&(b>100); out[inside]=x[inside]          # seen through the caption
    blk=((cv2.erode(p,np.ones((5,5),np.uint8))==0)|(hole>0)).astype(np.uint8); cs=smooth(x,blk); small=hole.copy(); mp=np.zeros_like(p); mp[822:1050,724:896]=1; mp&=p; small[mp>0]=0; out=np.where(small[...,None]>0,cs,out)
    info=''
    if nm=='A':
        box=np.zeros_like(p); box[648:764,596:1222]=1; seen=(box==0)&(b<=100); d,q,info=neck(u,p,seen); e=cv2.GaussianBlur(box.astype(np.float32),(0,0),2.2); body=cv2.GaussianBlur((q>.5).astype(np.float32),(0,0),1.1); g=w.astype(np.float32); wrong=(p>0)&(q<.5)&(box>0); g=np.where(cv2.dilate(wrong.astype(np.uint8),EL(5))[...,None]>0,world(w,p,box),g); f=(d*body[...,None]+g*(1-body[...,None])); near=cv2.dilate(((p>0)|(q>.5)).astype(np.uint8),EL(9)); e=(e*near)[...,None]; out=out*(1-e)+f*e
    # the back: dark cloth and the pattern of the pack
    ys,xs=np.where(p>0); y0,y1,x0,x1=max(ys.min()-8,0),min(ys.max()+9,1080),max(xs.min()-8,0),min(xs.max()+9,1920); q=slice(y0,y1),slice(x0,x1); hsv=cv2.cvtColor(u,cv2.COLOR_BGR2HSV); vis=(p>0)&(blk==0)&(np.arange(1080)[:,None]>y0+190); dk=x[vis]; dk=np.median(dk[dk.sum(1)<np.percentile(dk.sum(1),60)],axis=0) if len(dk) else np.array([40,40,20])
    no=((cv2.erode(p,EL(11))==0)|((hsv[...,2]>200)&(hsv[...,1]<80))|(hole>0)).astype(np.uint8); no[:y0+190]=1
    if nm=='B': no[1004:]=1
    a=out[q].copy(); m=mp[q]; d=cv2.distanceTransform(m,cv2.DIST_L2,5)[...,None]; a=np.where(m[...,None]>0,cs[q]*np.exp(-d/16)+dk*(1-np.exp(-d/16)),a); r=one(a,m,110,4,(no[q]>0).astype(np.uint8)&(m==0).astype(np.uint8)); r=np.where(m[...,None]>0,r,a); ed=cv2.GaussianBlur(m.astype(np.float32),(0,0),2.5)[...,None]; rb=cv2.GaussianBlur(r,(0,0),1.6); edge=((ed>.15)&(ed<.85)); r=np.where(edge&(p[q][...,None]>0),rb,r); out[q]=r
    return np.clip(out,0,255).astype(np.uint8),info
if __name__=='__main__':
    nm=sys.argv[1]; i,n=int(sys.argv[2]),int(sys.argv[3]); K=[]; O=[]
    for r in sys.argv[4:]:
        if r!='show': K+=list(range(*map(int,r.split(':'))))
    K=[k for k in K if os.path.exists(f'projects/edit04/cl/{nm}/w_{k:05d}.png')]; K=K[len(K)*i//n:len(K)*(i+1)//n]
    for k in K:
        o,inf=him(nm,k,rdp(nm,'w',k)); cv2.imwrite(f'projects/edit04/cl/{nm}/x_{k:05d}.png',o,[cv2.IMWRITE_PNG_COMPRESSION,1]); print(k,inf,end=' ',flush=True)
        if 'show' in sys.argv: O.append(o[520:1080,560:1160])
    if O: cv2.imwrite(f'projects/edit04/tmp/me2_{nm}.jpg',np.hstack(O),[1,90])
