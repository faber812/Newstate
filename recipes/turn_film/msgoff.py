"""Lifts the message off a recorded frame: the plate is see-through, so the real street under it comes back; only the thin letters are filled.
python msgoff.py part parts a b  -> cl/msg/fffff.png (rows Y0..Y1, columns X0..X1 only)"""
import sys,os,cv2,numpy as np; sys.path[:0]=['projects/edit04','.']
from sheet import rd
Y0,Y1,X0,X1=330,446,700,1200; W=X1-X0; PX=np.arange(700,1201,20)
GN={0:[1,1,1,1,.89,.81,.61,.45,.33,.29,.285,.285,.275,.27,.26,.255,.27,.30,.34,.39,.52,.67,.80,.93,.97,1],1:[1,1,1,1,.89,.79,.59,.46,.37,.30,.30,.30,.28,.275,.275,.275,.30,.32,.36,.42,.52,.66,.81,.95,.98,1],2:[1,1,1,1,.88,.78,.61,.48,.39,.34,.335,.335,.32,.31,.305,.305,.32,.36,.41,.46,.57,.69,.83,.95,.98,1]}
OF={0:-5.,1:-5.,2:13.}
SH={2716:(-9,1),2717:(-12,1),2718:(-12,.94),2719:(-7,.86),2720:(-2,.70),2721:(7,.46),2722:(17,.25),2723:(25,.10)}
z=np.load('projects/edit04/cl/msg.npz'); L0=np.zeros((1080,W),np.uint8); L0[346:432]=z['L']; xs=np.arange(W)+X0
gx=np.stack([np.interp(xs,PX,GN[c]) for c in range(3)],-1).astype(np.float32); ox=np.stack([OF[c]*(1-gx[:,c])/(1-gx[:,c].min()) for c in range(3)],-1).astype(np.float32)
rowp=np.interp(np.arange(1080),[352,353,354,355,356,357,358,419,420,421,422,423,424,425],[.05,.17,.41,.70,.90,.97,1,1,.99,.86,.64,.43,.25,0]).astype(np.float32); rowp[:352]=0; rowp[425:]=0
if os.path.exists('projects/edit04/cl/msglet.npz') and 'NOLET' not in os.environ:
    _l=np.load('projects/edit04/cl/msglet.npz'); LM=np.zeros((1080,W),np.float32); LC=np.zeros((1080,3),np.float32); LM[int(_l['T']):int(_l['B'])]=_l['m']; LC[int(_l['T']):int(_l['B'])]=_l['C']; LC[:int(_l['T'])]=_l['C'][0]; LC[int(_l['B']):]=_l['C'][-1]; _k=cv2.dilate((LM>.3).astype(np.uint8),np.ones((9,9),np.uint8)); _k[:, :80]=0; _k[:,440:]=0; LM=np.where(_k>0,LM,0); LM[LM<.02]=0; L3=np.zeros((1080,W,3),np.float32); L3[int(_l['T']):int(_l['B'])]=_l['m3']; L3=np.where(_k[...,None]>0,L3,0); L3[L3<.02]=0
def off(k,f):
    """BGR uint8 frame -> float strip (Y0..Y1, X0..X1) without the message, and the mask of filled letters"""
    dy,st=SH.get(k,(0,1.)); q=f[Y0:Y1,X0:X1].astype(np.float32); lm=np.roll(LM,dy,0)[Y0:Y1]*st; lc=np.roll(LC,dy,0)[Y0:Y1,None]; l3=np.minimum(np.roll(L3,dy,0)[Y0:Y1]*st,1); q=(q-l3*lc)/np.maximum(1-l3,.25); r=np.interp(np.arange(Y0,Y1)-dy,np.arange(1080),rowp)[:,None,None].astype(np.float32)*st; g=1-(1-gx[None])*r; o=ox[None]*r; w=(q-o)/g
    # what is left at the plate's two edges is measured against the picture outside and taken away
    T,B=354+dy,422+dy; m=lambda a,b: cv2.GaussianBlur(np.median(w[a-Y0:b-Y0],0)[None],(0,0),9)[0]
    if T-10>=Y0 and B+10<Y1:
        e0,i0,i1,e1=m(T-8,T-3),m(T+5,T+10),m(B-10,B-5),m(B+4,B+9); d0,d1=np.clip(e0-i0,-26,26),np.clip(e1-i1,-26,26); t=np.clip((np.arange(Y0,Y1)-T-4)/(B-T-8),0,1)[:,None,None]; w=w+(d0[None]*(1-t)+d1[None]*t)*np.minimum(r/.98,1)*.7
    w=np.clip(w,0,255).astype(np.float32); amp=((1/gx.mean(-1)-1)[None]*r[...,0])
    # the stretched picture shows the recorder's blocks: smoothed a little where it was stretched most
    n=cv2.bilateralFilter(w,7,26,2.2); k_=np.clip(amp/2.4,0,1)[...,None]; w=w*(1-k_)+n*k_
    l=(lm>.42*min(st*1.5,1)).astype(np.uint8); l=cv2.dilate(l,np.ones((3,3),np.uint8)) if st>.5 else l
    hard=(np.abs(np.interp(np.arange(Y0,Y1)-dy,np.arange(1080),rowp)[:,None]-.5)<.36)&(amp.max(0)[None]>.25); l|=hard.astype(np.uint8)
    o8=w.astype(np.uint8); v=cv2.inpaint(o8,l,4,cv2.INPAINT_TELEA).astype(np.float32); s=cv2.GaussianBlur(l.astype(np.float32),(0,0),.8)[...,None]; w=w*(1-s)+v*s
    # colour inside the line of letters: taken from just above and just below it; the light stays as it is
    a,b=377+dy-Y0,410+dy-Y0
    if a-6>=0 and b+6<=Y1-Y0:
        m=lambda q: cv2.GaussianBlur(np.median(q,0)[None],(0,0),3)[0]; ca,cb=m(w[a-6:a]),m(w[b:b+6]); t=((np.arange(a,b)-a)/(b-a))[:,None,None]; c=ca[None]*(1-t)+cb[None]*t; lw=(w[a:b]@np.array([.114,.587,.299],np.float32)); lc_=c@np.array([.114,.587,.299],np.float32)
        d=cv2.GaussianBlur(lw-lc_,(0,0),1.2); d=np.clip(d,-60,40); n=c*((lc_+d)/np.maximum(lc_,8))[...,None]; z=np.zeros((b-a,W),np.float32); z[:,82:438]=1; z=cv2.GaussianBlur(z,(0,0),4); e=np.minimum(np.arange(b-a),np.arange(b-a)[::-1]).clip(0,4)/4.; z=(z*e[:,None])[...,None]*min(1,st*1.4)*.9; w[a:b]=w[a:b]*(1-z)+n*z
    return np.clip(w,0,255),l
if __name__=='__main__':
    i,n,a,b=map(int,sys.argv[1:5]); K=list(range(a,b)); K=K[len(K)*i//n:len(K)*(i+1)//n]; os.makedirs('projects/edit04/cl/msg',exist_ok=True)
    for k,f in rd(K[0],K[-1]+1,1,1920,1080): w,_=off(k,f); cv2.imwrite(f'projects/edit04/cl/msg/{k:05d}.png',w.astype(np.uint8))
