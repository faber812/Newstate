"""2027 as a row of bulbs on a wire: points along the middle line of the figures -> tmp/num.npz (x along the row, z up, metres)"""
import numpy as np,os
from PIL import Image,ImageDraw,ImageFont
from skimage.morphology import skeletonize
F='projects/ny27/lab/fonts/Outfit.ttf'; f=ImageFont.truetype(F,600); f.set_variation_by_axes([420]); H=.66; P=[]; E=[]; x0=0.; n=0
for ch in '2027':
    b=f.getbbox(ch); im=Image.new('L',(b[2]-b[0]+40,b[3]-b[1]+40)); ImageDraw.Draw(im).text((20-b[0],20-b[1]),ch,font=f,fill=255); s=skeletonize(np.array(im)>128); y,x=np.nonzero(s); h=im.size[1]-40; k=H/h; q=np.stack([(x-20)*k,(h+20-y)*k],1); keep=[]
    # walk along the line from an end so that the spacing is even
    left=list(range(len(q))); nb=np.array([(np.abs(q-p).max(1)<1.6*k).sum() for p in q]); i=int(np.argmin(nb)); used=np.zeros(len(q),bool); order=[i]; used[i]=True
    while True:
        d=np.linalg.norm(q-q[order[-1]],axis=1); d[used]=9; j=int(np.argmin(d))
        if d[j]>8: break
        used[j]=True; order.append(j)
        if used.all(): break
    keep=[order[0]]
    for j in order[1:]:
        if np.linalg.norm(q[keep]-q[j],axis=1).min()>=.0285: keep.append(j)
    Q=q[keep]; d=np.linalg.norm(Q[:,None]-Q[None],axis=2); e=[(n+a,n+b_) for a in range(len(Q)) for b_ in range(a+1,len(Q)) if d[a,b_]<.044]; P.append(Q+[x0,0]); E+=e; n+=len(Q); x0+=q[:,0].max()-q[:,0].min()+.115
P=np.concatenate(P); np.savez('projects/ny27/tmp/num.npz',P=P,E=np.array(E)); print('bulbs',len(P),'wires',len(E),'width %.2f'%P[:,0].max())
