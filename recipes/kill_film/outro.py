"""The end: the fall played backwards, the island comes back, the question stands on the sea, the last picture is the first one of the film.
python outro.py out_dir from to step [scale]   (film frames 3920..4176) -> tmp/out/u/NNNN.png"""
import sys,os,cv2,math,time,numpy as np; sys.path[:0]=['projects/film02','.']
from fall import view,cam,pchip,W,H,F
A0,A1,Q0=3845,3920,3920                                          # 3845..3919 the fall backwards, two of its frames per frame; from Q0 on new pictures
def back(q):
    """film frame -> frame of the fall"""
    return 198-2*(q-A0)
E0=4176
def path(q):
    """camera of film frame q >= Q0-6"""
    K=[(q_,cam(back(q_))) for q_ in (3908,3914,3918,3921)]; G=lambda x,y,a:dict(x=x,y=y,alt=a,pitch=-89.7,yaw=0.)
    P=K+[(3962,G(2560,40,7150)),(4010,G(2700,40,7000)),(4104,G(2760,60,6800)),(4128,G(2500,70,6760)),(E0-10,G(330,166,6315)),(E0,cam(0)),(E0+8,cam(0))]; X=np.array([p[0] for p in P],float); g=lambda n,f=float:pchip(X,np.array([f(p[1][n]) for p in P]),float(q))
    return dict(x=g('x'),y=g('y'),alt=math.exp(g('alt',math.log)),pitch=g('pitch'),yaw=g('yaw'),fov=2*math.degrees(math.atan(960/F)))
if __name__=='__main__':
    from upper import *; from upper import WORDS as W0; import upper
    VI,MA='#b45cff','#ff5ad2'; NICK=os.environ.get('NICK','')
    def q(t,x,y,w,a,**k): return dict(text=t,x=x,y=y,width=w,yaw=0,tall=1.0,z=30,space=-.02,glow=1.5,**{'in':a,'out':4146,'fade':12},**k)
    Q=[q('WHERE',6250,1180,3550,3930,font=UB,weight=800),q('NEXT?',6250,-120,3550,3938,font=UB,weight=800),q(NICK,6250,-1330,1900,3950,font=UB,weight=700,color=VI,color2=MA)]
    d,a,b,st=sys.argv[1],*map(int,sys.argv[2:5]); sc=float(sys.argv[5]) if len(sys.argv)>5 else 1.; os.makedirs(d,exist_ok=True); w=World(S+'world_gold'); w_,h_=int(W*sc)//4*4,int(H*sc)//4*4; at,rows=words(W0+Q); T=time.time(); n=0
    for k in range(a,b,st):
        p=f'{d}/{k:04d}.png'
        if os.path.exists(p): continue
        r=rows.copy()
        for i,x in enumerate(W0+Q):
            v=1. if i<len(W0) else min(max((k-x['in'])/x['fade'],0),1)*min(max((x['out']-k)/x['fade'],0),1); r[i,16]=v*v*(3-2*v)*x.get('opacity',1)
        c0,c1=path(k-.3),path(k+.3); mv=(abs(c1['x']-c0['x'])+abs(c1['y']-c0['y']))/c0['alt']*F+abs(math.log(c1['alt']/c0['alt']))*900; sub=1 if mv<.8 else min(max(int(mv/1.6)+2,3),12)
        im=w.frame([path(k+((j+.5)/sub-.5)*.6) for j in range(sub)],w_,h_,clouds=-.6,haze=1.1e-5,drift=float(k-E0),seed=k%997,exposure=EXPO,puffs=PUFFS,atlas=at,rows=r); cv2.imwrite(p,cv2.resize(im,(w_,w_*9//16),interpolation=cv2.INTER_CUBIC)[...,::-1],[16,1]); n+=1; print(k,'sub',sub,'%.1fs'%((time.time()-T)/n),flush=True)
