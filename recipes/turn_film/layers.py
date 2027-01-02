"""The closing place in layers, each with its own outline, colours and distances.  python layers.py -> cl/hL.npz, tmp/hL.jpg
back to front: far (trees, roofs), tree, tower, land (road, hill), hut"""
import sys,cv2,numpy as np; sys.path[:0]=['projects/edit04','.']
from scipy.ndimage import distance_transform_edt as edt
from pm import patch,smooth
W,H=1920,1080; K=2
RID=np.float32([(0,712),(75,708),(215,716),(300,708),(360,680),(410,645),(445,618),(470,603),(520,578),(600,553),(700,534),(800,509),(900,486),(1000,467),(1060,457),(1130,449),(1200,447),(1290,452),(1309,459),(1320,470),(1362,472),(1372,482),(1400,496),(1425,500),(1440,509),(1460,514),(1480,523),(1497,531),(1510,542),(1530,548),(1550,558),(1570,565),(1590,576),(1615,593),(1640,604),(1660,615),(1700,640),(1745,662),(1775,676),(1830,694),(1920,722)])
HUT=np.int32([(72,764),(74,700),(112,668),(112,640),(140,640),(150,668),(192,676),(216,640),(212,580),(222,549),(345,550),(385,556),(430,561),(452,567),(468,579),(464,610),(462,668),(442,676),(432,738),(348,760),(236,760),(228,700),(206,690),(200,764)])
def poly(p,soft=1.2): m=np.zeros((H*K,W*K),np.uint8); cv2.fillPoly(m,[np.int32(np.float32(p)*K)],255); return cv2.GaussianBlur(m,(0,0),soft).astype(np.float32)/255
def near(a,ok):
    ix=edt(~ok,return_distances=False,return_indices=True); return a[ix[0],ix[1]]
if __name__=='__main__':
    z=np.load('projects/edit04/cl/hA.npz'); im=z['im']; al=z['al'].astype(np.float32)/255; inv=z['inv']; a1=cv2.resize(al,(W,H),interpolation=cv2.INTER_AREA); L={}
    y=np.arange(H*K)[:,None]+.5; rx=np.interp((np.arange(W*K)+.5)/K,RID[:,0],RID[:,1])*K; below=np.clip((y-rx[None])/2+.5,0,1).astype(np.float32); loose=np.clip((y-(rx[None]-13*K))/2+.5,0,1).astype(np.float32)
    hut=poly(HUT)*np.maximum(al,poly(HUT+np.int32([0,0]),3)>.97); xs=(np.arange(W*K)[None]+.5)/K; free=((xs>478)&(xs<632))|((xs>850)&(xs<900))|((xs>1128)&(xs<1496))          # here only the sky stands behind the ridge: every blade counts
    g=(im[...,1].astype(np.float32)-im[...,0]>22); land=np.where(free,loose*al*np.maximum(below,g),below)*1.; land=np.clip(land,0,1)
    def box(x0,y0,x1,y1): m=np.zeros((H*K,W*K),np.float32); m[y0*K:y1*K,x0*K:x1*K]=1; return m
    tower=al*box(896,60,1130,500); tree=al*poly([(600,240),(880,240),(850,470),(842,497),(822,503),(802,506),(790,514),(772,519),(757,528),(738,535),(715,535),(698,525),(680,514),(652,513),(638,500),(630,480)],1.); far=al*np.where(xs>1400,1-np.clip((y-rx[None]-3*K)/2,0,1),1)*np.maximum(box(0,300,232,725),box(1642,520,1920,650))*(1-poly(HUT,1.)*(xs>205))
    crown=al*box(218,478,362,551)
    im0=im.copy()
    def big(a,least):
        """crumbs in the sky go"""
        n,l,st,_=cv2.connectedComponentsWithStats((a>.25).astype(np.uint8)); ok=np.zeros(n,bool); ok[1:]=st[1:,4]>=least; k=cv2.dilate(ok[l].astype(np.uint8),np.ones((5,5),np.uint8)); return a*k
    far=big(far,6000); tower=big(tower,9000); tree=big(tree,9000); crown=big(crown,6000)
    def layer(n,a,iv,ext,flat,rad=60,im=None):
        """colours run on past the edge (ext pixels), distances too"""
        a8=cv2.resize(a,(W,H),interpolation=cv2.INTER_AREA); ys,x_=np.where(a8>.02); x0,x1,y0,y1=max(0,x_.min()-ext),min(W,x_.max()+ext+1),max(0,ys.min()-ext),min(H,ys.max()+ext+1); q=slice(y0,y1),slice(x0,x1); q4=slice(y0*K,y1*K),slice(x0*K,x1*K); d=iv[q].copy(); ok=(a8[q]>.9)&(d>0)
        if flat: d=np.full_like(d,np.median(d[ok]) if flat is True else 1/flat)
        else: d=cv2.GaussianBlur(near(d,ok),(0,0),2.)
        L[n]=(im[q4],a[q4],d.astype(np.float32),(x0,y0)); print(n,(x0,y0,x1,y1),'distance %.1f'%(1/np.median(d[ok])))
    # the land: hut, trunk and everything that stands on it out of the picture first
    s=cv2.resize(im,(W,H),interpolation=cv2.INTER_AREA).astype(np.float32); hm=(cv2.resize(poly(HUT,1.),(W,H),interpolation=cv2.INTER_AREA)>.02).astype(np.uint8); hm=cv2.dilate(hm,np.ones((13,13),np.uint8)); b1=cv2.resize(below,(W,H),interpolation=cv2.INTER_AREA); hole=(hm>0)&(b1>.3); nol=(b1<.5); q=slice(560,800),slice(40,620); from pm import one
    r=one(s[q],hole[q].astype(np.uint8),220,3,(nol[q]&~hole[q]).astype(np.uint8)); s2=s.copy(); s2[q]=np.where(hole[q][...,None],r,s[q]); e=cv2.resize(cv2.GaussianBlur(hole.astype(np.float32),(0,0),1.5),(W*K,H*K),interpolation=cv2.INTER_LINEAR)[...,None]; lim=np.clip(im*(1-e)+cv2.resize(s2,(W*K,H*K),interpolation=cv2.INTER_CUBIC)*e,0,255).astype(np.uint8)
    # distances of the land: never those of things on it, never the runaway edge under the sky
    yy=np.arange(H)[:,None]; r1=np.interp(np.arange(W)+.5,RID[:,0],RID[:,1])[None]; ok=(yy>r1+13)&(inv>0)&(hm==0); d=inv.copy(); d=near(d,ok); d=np.where(ok,inv,cv2.GaussianBlur(d,(0,0),5)); d=np.maximum(d,1/90.); d=cv2.GaussianBlur(d,(0,0),1.5); cv2.setNumThreads(3)
    y0=420; L['land']=(lim[y0*K:],land[y0*K:],d[y0:].astype(np.float32),(0,y0))
    imT=im
    # under the ridge tower and tree go on: their lowest visible rows stretched down
    def down(a,x0,x1,n,up=None):
        out=im.copy(); o=a.copy()
        for x in range(x0*K,x1*K):
            b=int(rx[x])-((3 if x<1050*K else 17) if up is None else up)*K; 
            if b-2*K<0: continue
            src=np.arange(1,n*K+1); k_=np.clip(b-src,0,None); out[b:b+n*K,x]=im[k_,x]; o[b:b+n*K,x]=a[k_,x]
        return out,o
    i2,tower=down(tower*1.,900,1128,45); i3,tree=down(tree*1.,716,756,60,4); rs=rx.copy(); rx[1790*K:]=np.minimum(rx[1790*K:],652*K); i4,far=down(far*1.,1400,1920,90,5); rx[:]=rs; rx[:]=549*K; i5,crown=down(crown*1.,226,346,40,3); rx[:]=rs; iv2=np.full_like(inv,0); rd_=np.clip(np.interp(np.arange(W)+.5,RID[:,0],RID[:,1]),0,H-1); ri=d[np.clip(rd_+16,0,H-1).astype(int),np.arange(W)]; iv2=np.where(np.arange(W)[None]>1400,np.median(ri[1500:1900])*.86,inv)
    layer('far',far,iv2,4,False,im=i4); layer('tree',tree,inv,4,42.,im=i3); layer('tower',tower,inv,4,58.,im=i2); layer('crown',crown,inv,4,39.4,im=i5); layer('hut',hut,inv,4,True,im=im0)
    np.savez('projects/edit04/cl/hL.npz',sky=z['sky'],**{f'{n}_{k}':v for n,t in L.items() for k,v in zip(('im','al','inv','at'),t)})
    O=[]
    for n,(i,a,d,at) in L.items(): c=np.zeros((H,W,3),np.float32)+np.float32([200,0,200]); h,w=d.shape; i_=cv2.resize(i,(w,h),interpolation=cv2.INTER_AREA); a_=cv2.resize(a,(w,h),interpolation=cv2.INTER_AREA)[...,None]; q=slice(at[1],at[1]+h),slice(at[0],at[0]+w); c[q]=c[q]*(1-a_)+i_*a_; O.append(cv2.resize(c,(960,540),interpolation=cv2.INTER_AREA))
    O.append(O[0]*0); cv2.imwrite('projects/edit04/tmp/hL.jpg',np.vstack([np.hstack(O[i:i+2]) for i in (0,2,4)]),[1,90])
