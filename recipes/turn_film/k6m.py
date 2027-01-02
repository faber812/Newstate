"""Whole frames 2665-2723 without the message.  python k6m.py part parts -> pc/msg/fffff.png"""
import sys,os,cv2,numpy as np; sys.path[:0]=['projects/edit04','.']
from wash import setup,unblend,E3
from sheet import rd
from k6b import homo,D
S=setup('B'); G=lambda m,s: cv2.GaussianBlur(m.astype(np.float32),(0,0),s)
i,n=int(sys.argv[1]),int(sys.argv[2]); K=list(range(2665,2724)); K=K[i::n]; os.makedirs('projects/edit04/pc/msg',exist_ok=True); im=cv2.imread(D+'ref_2732.png'); z=np.load(D+'ref_2732.npz')
for k,f in ((k,next(rd(k,k+1,1,1920,1080))[1]) for k in K):
    w=cv2.imread(f'projects/edit04/cl/msg/{k:05d}.png').astype(np.float32); o=f.astype(np.float32); own=o.copy(); own[330:446,700:1200]=w; ok=0
    if k>=2684:
        u,b=unblend('B',k,f,S); g=cv2.resize(cv2.cvtColor(u,cv2.COLOR_BGR2GRAY),None,fx=.5,fy=.5,interpolation=cv2.INTER_AREA); m=(cv2.dilate((b>0).astype(np.uint8),E3(9))==0).astype(np.uint8); m[:,1420:]=0; m[620:]=0; m[400:,820:1120]=0; m=cv2.resize(m,(960,540),interpolation=cv2.INTER_NEAREST); p,d=cv2.SIFT_create(2500,contrastThreshold=.02).detectAndCompute(g,m*255); p=np.array([q.pt for q in p],np.float32)/.5+.5
        try: H,ok,al=homo((z['p'],z['d']),(p,d))
        except Exception: H,ok=None,0
        if H is not None and ok>=18:
            q=cv2.warpPerspective(im,H,(1920,1080),flags=cv2.INTER_CUBIC,borderMode=cv2.BORDER_REFLECT_101).astype(np.float32); e=np.abs(G(q,4.5)-G(own,4.5)).max(-1); e=cv2.dilate(e,E3(9)); a=np.clip((34-e)/12,0,1); a=G(a,3); s=np.zeros((1080,1920),np.float32); s[340:446,710:1190]=1; a=a*G(s,4); own=own*(1-a[...,None])+q*a[...,None]
    s=np.zeros((1080,1920),np.float32); s[336:440,706:1194]=1; s=G(s,3.)[...,None]; r=o*(1-s)+own*s; cv2.imwrite(f'projects/edit04/pc/msg/{k:05d}.png',np.clip(r,0,255).astype(np.uint8),[cv2.IMWRITE_PNG_COMPRESSION,1]); print(k,ok,end=' ',flush=True)
