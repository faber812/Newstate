"""The player in the room, his mask for every frame (body, axe on his back, rifle).  python him3.py part parts a b -> cl/him3/<k>.png"""
import sys,os,cv2,numpy as np; sys.path[:0]=['projects/film02','projects/edit04','.']
import sam
from sheet import rd
from pm import smooth
W,H=1920,1080; i,n,a,b=map(int,sys.argv[1:5]); os.makedirs('projects/edit04/cl/him3',exist_ok=True); z=np.load('projects/edit04/cl/tc_plain.npz'); T=z['T'].astype(np.float32); C=z['C'].astype(np.float32)
hole=np.zeros((H,W),np.uint8)
for x0,x1,y0,y1 in ((726,886,818,1052),(614,690,910,1066),(0,1320,1018,1066)): hole[y0:y1,x0:x1]=1
def best(e,p): m,q=sam.decode(e,None,[(min(max(x,2),1918),min(max(y,2),1078),l) for x,y,l in p],(H,W)); return (cv2.resize(m[int(np.argmax(q))],(W,H),interpolation=cv2.INTER_LINEAR)>0).astype(np.uint8)
for j,(k,f) in enumerate(rd(a,b,1,W,H)):
    if j%n!=i: continue
    u=f.astype(np.float32).copy(); q=slice(822,922),slice(912,1182); u[q]=np.clip((u[q]-C[q])/np.maximum(T[q],.35)[...,None],0,255)
    if k<1078: q=slice(660,742),slice(712,1210); tx=(f[q].min(-1)>120).astype(np.uint8); v=np.clip(u[q]/.42,0,255); u[q]=smooth(v,cv2.dilate(tx,np.ones((5,5),np.uint8)))
    s=smooth(u[500:1080,460:1240],hole[500:1080,460:1240]); u[500:1080,460:1240]=np.where(hole[500:1080,460:1240][...,None]>0,s,u[500:1080,460:1240]); v=np.clip(u,0,255).astype(np.uint8)
    hs=cv2.cvtColor(v,cv2.COLOR_BGR2HSV); red=((hs[...,0]<7)|(hs[...,0]>172))&(hs[...,1]>170)&(hs[...,2]>110); red[:540]=0; red[735:]=0; red[:,:700]=0; red[:,1010:]=0; l=cv2.connectedComponentsWithStats(cv2.morphologyEx(red.astype(np.uint8),cv2.MORPH_OPEN,np.ones((7,7),np.uint8))); c=1+int(np.argmax(l[2][1:,4])) if l[0]>1 else 0; hx,hy=l[3][c] if c else (835,640)
    e=sam.embed(v[...,::-1],1); body=[(hx,hy,1),(hx-25,hy+125,1),(hx-60,hy+260,1),(hx-20,hy+380,1),(hx+80,hy+290,1),(hx+55,hy+170,1),(hx-230,hy+40,0),(hx+230,hy+60,0),(hx+215,hy+250,0),(hx+60,hy-100,0),(hx-90,hy-90,0)]
    g=(v.min(-1)>185); g[:470]=0; g[800:]=0; g[:,:int(hx)+62]=0; g[:,int(hx)+125:]=0; gy,gx=np.where(g); m=best(e,body)
    if len(gx)>250 and np.ptp(gy)>110: g2=best(e,[(float(np.median(gx)),float(np.percentile(gy,30)),1),(float(np.median(gx)),float(np.percentile(gy,75)),1),(hx,hy,0),(hx+230,hy+20,0)]); g2=g2 if g2.sum()<16000 else np.zeros_like(m); m|=g2
    ax=best(e,[(hx-180,hy+205,1),(hx-165,hy+245,1),(hx-90,hy+300,0),(hx-290,hy+200,0),(hx-200,hy+80,0),(hx-120,hy+110,0)]); ax=ax if ax.sum()<26000 else np.zeros_like(m); col=(((hs[...,0]>138)&(hs[...,0]<168)|(hs[...,0]>21)&(hs[...,0]<34))&(hs[...,1]>140)&(hs[...,2]>120)|(hs[...,0]>94)&(hs[...,0]<112)&(hs[...,2]>190)&(hs[...,1]>90)|(hs[...,2]<36)); bx=np.zeros_like(m); bx[int(hy)+140:int(hy)+370,int(hx)-235:int(hx)-95]=1; m|=(ax&bx)|cv2.morphologyEx((col&(bx>0)).astype(np.uint8),cv2.MORPH_CLOSE,np.ones((9,9),np.uint8))
    m[:470]=0; m[:,:540]=0; m[:,1060:]=0; m[818:1066,724:888]=1; m=cv2.morphologyEx(m,cv2.MORPH_CLOSE,np.ones((7,7),np.uint8)); m=cv2.morphologyEx(m,cv2.MORPH_OPEN,np.ones((3,3),np.uint8)); l=cv2.connectedComponentsWithStats(m); m=(l[1]==(1+int(np.argmax(l[2][1:,4])))).astype(np.uint8); cv2.imwrite(f'projects/edit04/cl/him3/{k:05d}.png',m*255); print(k,int(hx),int(hy),'%.3f'%m.mean(),'gun' if len(gx)>250 and np.ptp(gy)>110 else '',flush=True)
