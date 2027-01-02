"""The ending, frame by frame: live picture -> the same place in 3D, take-off, words out of the hill.  python endfilm.py part parts a b step [redo] -> pc/f/<frame>.png"""
import sys,os,cv2,numpy as np; sys.path[:0]=['projects/edit04','.']
import endpath; from endpath import cam,live,RY
from endcam import End; from sign3d import Sign; from zone import dz; from sheet import rd
W,H=1920,1080; ss=lambda a,b,x:(lambda q:q*q*(3-2*q))(np.clip((x-a)/(b-a),0,1))
T0=2519; DIST=2.7
E=End(); _S=[]; h=np.load('projects/edit04/cl/hud9.npz'); HA=h['A'].astype(np.float32)[...,None]; HQ=h['P'].astype(np.float32); _m={}
def him(o,i,c):
    """the runner keeps his own way while the camera leaves him"""
    n=i-T0; k=4483+n; k=4484 if k<4484 else k
    while k>4512: k-=27
    m=_m.get(k)
    if m is None: m=cv2.imread(f'projects/edit04/cl/him9/{k:05d}.png',-1).astype(np.float32); m[...,:3]*=m[...,3:]/255; _m[k]=m
    Cl,Rl,fl=live(i); C,R,f=c; P=[]
    for u,v in ((500,560),(1200,560),(850,1080)): q=np.array([(u-W/2)/fl*DIST,(v-H/2)/(fl*RY)*DIST,DIST])@Rl+Cl; q=np.asarray(R)@(q-C); P.append((W/2+f*q[0]/max(q[2],.2),H/2+f*RY*q[1]/max(q[2],.2)))
    if min(p[1] for p in P[:2])>H+40: return o
    M=cv2.getAffineTransform(np.float32([(500,560),(1200,560),(850,1080)]),np.float32(P)); g=cv2.copyMakeBorder(m,0,260,0,0,cv2.BORDER_REPLICATE); w=cv2.warpAffine(g,M,(W,H),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT); a=w[...,3:]/255; return o*(1-a)+w[...,:3]
def pic(i):
    c=cam(i); t=(i-T0)/(2609-T0); g=float(ss(.05,.9,t)); wb=float(1-ss(.30,.72,t)); o,Z=E.view(*c,wb,g)
    if i>=2560:
        if not _S: _S.append(Sign())
        o=_S[0].draw(i,o,Z,c)
    if i<2580: o=him(o,i,c)
    k=float(1-ss(2521,2537,i))
    if k>0: o=o*(1-HA*k)+HQ*k
    x=float(1-ss(2518.,2525.,i))
    if x>0: import k9; o=o*(1-x)+k9.pic(i).astype(np.float32)*x
    return np.clip(o,0,255).astype(np.uint8)
if __name__=='__main__':
    p,n,a,b,s=map(int,sys.argv[1:6]); os.makedirs('projects/edit04/pc/f',exist_ok=True); out=sys.argv[7] if len(sys.argv)>7 else 'projects/edit04/pc/f'; os.makedirs(out,exist_ok=True)
    for i in range(a,b,s)[p::n]:
        q=f'{out}/{i:05d}.png'
        if os.path.exists(q) and 'redo' not in sys.argv: continue
        cv2.imwrite(q[:-4]+'.t.png',pic(i),[1,1]); os.replace(q[:-4]+'.t.png',q); print(i,end=' ',flush=True)
