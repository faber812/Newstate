"""Sixth kill, second step: homographies of the far scene between frames, two filled reference pictures, and from them every frame without interface.
python k6b.py refs | python k6b.py part parts a b [show]   -> cl/K6/w_fffff.png"""
import sys,os,cv2,numpy as np; sys.path[:0]=['projects/edit04','.']
from wash import setup,E3,fill
from pm import patch
D='projects/edit04/cl/K6/'; S=setup('B'); REF=(2732,2776)
def load(k): u=cv2.imread(D+f'u_{k:05d}.png'); z=np.load(D+f'm_{k:05d}.npz'); return u,z['bad'],cv2.dilate((z['gun']>127).astype(np.uint8),E3(9)),cv2.dilate((z['en']>127).astype(np.uint8),E3(15)) if 'en' in z else np.zeros((1080,1920),np.uint8)
def hid(k,u,gun):
    """what the interface really hides here: letters and icons, the small map, the name line; not the message (gone by now), not the caption on the gun"""
    m=cv2.dilate(S['m'],E3(5)); m[340:432,640:1340]=0; m[560:640,80:320]=0; o=m.copy(); o[822:1050,724:896]=1; o[530:620,60:302]=1; o[1018:1066,120:1235]|=cv2.dilate(S['m'],E3(9))[1018:1066,120:1235]
    top=np.zeros_like(o); g=cv2.cvtColor(u,cv2.COLOR_BGR2GRAY); q=cv2.morphologyEx(g,cv2.MORPH_TOPHAT,E3(13)); top[:96,600:1330]=(q[:96,600:1330]>16); o|=cv2.dilate(top,E3(5)); o[20:44,620:1320]=1
    hv=cv2.cvtColor(u,cv2.COLOR_BGR2HSV); q=((hv[...,0]>4)&(hv[...,0]<20)&(hv[...,1]>135)&(hv[...,2]>160)).astype(np.uint8); q[:150]=0; q[330:]=0; q[:,:820]=0; q[:,1090:]=0; q=cv2.morphologyEx(q,cv2.MORPH_OPEN,E3(3)); o|=cv2.dilate(q,E3(17))          # the orange mark of a bullet
    for x,y,r in ((1630,452,50),(1630,508,30),(1739,578,46),(1355,972,58),(1448,985,52),(568,853,54),(500,983,48),(208,705,56),(1243,104,36)): cv2.circle(o,(x,y),r,1,-1)
    o[120:380,1830:1905]=1; o[440:510,70:600]=0
    keep=(gun>0).copy(); keep[822:1050,724:896]=False; o[keep]=0; return o
def feats(u,bad,gun,en):
    k=.5; g=cv2.resize(cv2.cvtColor(u,cv2.COLOR_BGR2GRAY),None,fx=k,fy=k,interpolation=cv2.INTER_AREA); m=((cv2.dilate((bad>0).astype(np.uint8),E3(9))|gun|cv2.dilate(en,E3(31)))==0).astype(np.uint8); m[:,1420:]=0; m[620:]=0; m=cv2.resize(m,(960,540),interpolation=cv2.INTER_NEAREST); p,d=cv2.SIFT_create(2500,contrastThreshold=.02).detectAndCompute(g,m*255); return np.array([q.pt for q in p],np.float32)/k+.5,d
def homo(a,b):
    """points of a -> b"""
    m=cv2.BFMatcher().knnMatch(a[1],b[1],k=2); g=[x for x,y in m if x.distance<.72*y.distance]; A=np.float32([a[0][x.queryIdx] for x in g]); B=np.float32([b[0][x.trainIdx] for x in g]); H,i=cv2.findHomography(A,B,cv2.USAC_MAGSAC,1.5,maxIters=6000,confidence=.9999); return H,int(i.sum()),len(g)
if __name__=='__main__':
    if sys.argv[1]=='refs':
        for r in REF:
            u,bad,gun,en=load(r); h=hid(r,u,gun); M=(h|cv2.dilate(gun,E3(7))|en).astype(np.uint8); w=patch(u.astype(np.float32),M,70,40); cv2.imwrite(D+f'ref_{r}.png',np.clip(w,0,255).astype(np.uint8)); p,d=feats(u,bad,gun,en); np.savez(D+f'ref_{r}.npz',p=p,d=d,M=M); print(r,len(p))
        raise SystemExit
    i,n,a,b=map(int,sys.argv[1:5]); K=list(range(a,b)); K=K[i::n]; R={r:(cv2.imread(D+f'ref_{r}.png'),np.load(D+f'ref_{r}.npz')) for r in REF}; O=[]
    for k in K:
        if not os.path.exists(D+f'm_{k:05d}.npz'): print('no',k); continue
        u,bad,gun,en=load(k); r=REF[0] if k<2746 else REF[1]; im,z=R[r]; H,ok,all_=homo((z['p'],z['d']),feats(u,bad,gun,en)); h=hid(k,u,gun); h[0:104,600:1330]=1; q=cv2.warpPerspective(im,H,(1920,1080),flags=cv2.INTER_CUBIC,borderMode=cv2.BORDER_REFLECT_101).astype(np.float32)
        if r==REF[1] and k<2776:          # where this reference shows the near wall the earlier one still shows the house and the road
            from k6w import edge
            im0,z0=R[REF[0]]; H0,ok0,_=homo((z0['p'],z0['d']),feats(u,bad,gun,en)); rw=(np.arange(1920)[None]>edge(im)[:,None]-14).astype(np.float32); rw[:,1900:]=1; m=cv2.warpPerspective(rw,H,(1920,1080),borderValue=1.)
            if ok0>=14: q0=cv2.warpPerspective(im0,H0,(1920,1080),flags=cv2.INTER_CUBIC,borderMode=cv2.BORDER_REFLECT_101).astype(np.float32); m=cv2.GaussianBlur(m,(0,0),2)[...,None]; q=q*(1-m)+q0*m
        # the near wall moves by itself: there the fill comes from its own surroundings
        x=u.astype(np.float32); vis=((h|gun|en)==0).astype(np.float32); gv=np.maximum(cv2.GaussianBlur(vis,(0,0),16),1e-3)[...,None]; e=np.abs(cv2.GaussianBlur((q-x)*vis[...,None],(0,0),16)/gv).mean(-1); own=np.clip((e-24)/16,0,1); from k6w import edge; bb=edge(u); own[:,:1180]=0; own=own*((np.arange(1920)[None]>bb[:,None]-4)|((np.arange(1080)[:,None]>700)&(np.arange(1920)[None]>1180))); f=fill(x,h) if own.max()>0 else x; q=q*(1-own[...,None])+f*own[...,None]
        s=cv2.GaussianBlur(h.astype(np.float32),(0,0),1.6); s=np.maximum(np.clip(s*1.9-.45,0,1),0)[...,None]; w=x*(1-s)+q*s; cv2.imwrite(D+f'w_{k:05d}.png',np.clip(w,0,255).astype(np.uint8),[cv2.IMWRITE_PNG_COMPRESSION,1]); np.save(D+f'H_{k:05d}.npy',H); print(k,ok,all_,end='  ',flush=True)
        if 'show' in sys.argv: O.append(np.clip(w,0,255).astype(np.uint8))
    if O: cv2.imwrite('projects/edit04/tmp/k6b.jpg',cv2.resize(np.vstack(O),None,fx=.75,fy=.75,interpolation=cv2.INTER_AREA),[1,90])
