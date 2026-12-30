"""The island part of the fall: python upper.py out_dir from to step [scale]  -> png 1920x1080"""
import sys,os,cv2,time,numpy as np; sys.path[:0]=['projects/film02','.']; from studio.world import World,words; from fall import view,W,H
S='projects/film02/lab/'; UB=S+'fonts/Unbounded.ttf'; BC=S+'home/fonts/BarlowCondensed-SemiBold.ttf' if os.path.exists(S+'home/fonts') else S+'fonts/BarlowCondensed-SemiBold.ttf'
def town(t,x,y,w,op=.86): return dict(text=t,x=x,y=y,width=w,yaw=0,tall=1.0,z=260,font=BC,space=.06,opacity=op,**{'in':-9,'out':.93,'fade':.22})
WORDS=[town('67',330,1050,330),town('69',-640,-60,330),
 town('GEORGOPOL',-2300,1560,1250),town('YASNAYA',1420,1880,980),town('ROZHOK',-420,1500,720),town('MYLTA POWER',3250,-560,1150),town('MILITARY BASE',470,-2330,1500),town('NOVOREPNOYE',2230,-2010,1240),town('STALBER',1700,2830,900),town('SEVERNY',-330,2900,860),town('PRIMORSK',-2600,-1960,980),town('GATKA',-2250,140,640),town('LIPOVKA',3080,900,820),town('MYLTA',2150,-470,560)]
class Upper:
    def __init__(s,scale=1.): s.w=World(S+'world' if DAY else S+'world_gold'); s.W,s.H=int(W*scale)//4*4,int(H*scale)//4*4; s.at,s.rows=words(WORDS)
    def frame(s,k,sub=None):
        sub=sub or (3 if k<40 or 68<=k<98 else 14)
        t=k/60; r=s.rows.copy()
        for i,w in enumerate(WORDS): v=min(max((w['out']-t)/w['fade'],0),1); r[i,16]=v*v*(3-2*v)*w.get('opacity',1)
        c=[view(k+((j+.5)/sub-.5)*.6) for j in range(sub)]; up=np.clip((c[0]['alt']-1900)/1500,0,1)
        im=s.w.frame(c,s.W,s.H,clouds=-.6,haze=1.1e-5,drift=60*t,seed=k,exposure=EXPO,puffs=PUFFS,atlas=s.at,rows=r); return cv2.resize(im,(s.W,s.W*9//16),interpolation=cv2.INTER_CUBIC)
DAY=os.environ.get('LOOKDAY','0')=='1'; EXPO=float(os.environ.get('EXPO','1.12')); PUFFS=[[-4700,2300,800,2.6],[5200,1500,800,2.4],[-4300,-2300,700,2.2],[4900,-2100,800,2.4],[-90,-1900,330,2.6],[2620,-1650,330,2.2]]
if __name__=='__main__':
    d,a,b,st=sys.argv[1],*map(int,sys.argv[2:5]); sc=float(sys.argv[5]) if len(sys.argv)>5 else 1.; os.makedirs(d,exist_ok=True); u=Upper(sc); T=time.time(); n=0
    for k in range(a,b,st):
        p=f'{d}/{k:04d}.png'
        if os.path.exists(p): continue
        cv2.imwrite(p,u.frame(k)[...,::-1],[16,1]); n+=1; print(k,'%.1fs'%((time.time()-T)/n),flush=True)
