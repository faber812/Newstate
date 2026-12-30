"""The names of the island map again: all of one size (67 and 69 like the others), larger for a phone, the place where the film began in gold at the end, the question
with clean edges. Only the parts of the finished map pictures round the letters are drawn, the rest stays as it is.
python relabel.py dive|out from to [step]   -> tmp/dive/u/NNNN.png, tmp/out/u/NNNN.png (the first version stays in u0/)
python relabel.py ru|en from to [step]      -> tmp/out/ru/NNNN.png: the closing words instead of the question"""
import sys,os,cv2,math,shutil,time,numpy as np; sys.path[:0]=['projects/film02','.']
import studio.world as SW; from studio.world import World,words,project
from upper import S,UB,BC,WORDS,PUFFS,EXPO; from fall import view,W,H
GOLD=(1.04,.37,.060)                                               # light, not a screen colour: through the film curve it comes out as warm gold
EM=292.; PLACE={'MYLTA POWER':(3470,-720,255.),'MYLTA':(2110,-420,EM),'LIPOVKA':(3130,900,EM),'NOVOREPNOYE':(2300,-2010,EM),'STALBER':(1700,2690,EM),'SEVERNY':(-330,2850,EM)}
def em(t,sp=.06):
    from PIL import ImageFont
    f=ImageFont.truetype(BC,200); return (sum(f.getlength(c) for c in t)+sp*200*(len(t)-1))/200
NEW=[]
for q in WORDS:
    x,y,e=PLACE.get(q['text'],(q['x'],q['y'],EM)); NEW.append(dict(q,x=x,y=y,width=e*em(q['text']),opacity=.93,z=560 if q['text']=='STALBER' else 260))
EDGE=('SEVERNY','STALBER')                                         # cut by the top of the picture in the opening: only at the end
def span(cams,w,pad):
    hw=w['width']/2+30; hh=(.55*w['width']/max(em(w['text']),.5)+40) if w['font']==BC else 520; P=[project(c,W,H,w['x']+a*hw,w['y']+b*hh,w['z']) for c in (cams[0],cams[-1]) for a in (-1,1) for b in (-1,1)]
    if any(p is None for p in P): return None
    P=np.array(P); return [*(P.min(0)-pad),*(P.max(0)+pad)]
def windows(cams,pairs):
    """parts of the 1920x880 picture that hold the old and the new letters; edges on multiples of 22 lines (22 of 880 are 27 of 1080)"""
    B=[]
    for ws in pairs:
        q=[span(cams,w,12) for w in ws]; q=[a for a in q if a]
        if not q: continue
        q=np.array(q); x0,y0=q[:,:2].min(0); x1,y1=q[:,2:].max(0); x0,x1=int(max(x0//8*8,0)),int(min(-(-x1//8)*8,W)); y0,y1=int(max(y0//22*22,0)),int(min(-(-y1//22)*22,H))
        if x1-x0>8 and y1-y0>8: B.append([x0,y0,x1,y1])
    go=True
    while go:                                                        # windows that touch become one
        go=False
        for i in range(len(B)):
            for j in range(i+1,len(B)):
                a,b=B[i],B[j]
                if min(a[2],b[2])>max(a[0],b[0]) and min(a[3],b[3])>max(a[1],b[1]): B[i]=[min(a[0],b[0]),min(a[1],b[1]),max(a[2],b[2]),max(a[3],b[3])]; B.pop(j); go=True; break
            if go: break
    return B
_cov=SW._cover; _keep={}
def cover(cl,c,d,P):
    if _keep.get('k')!=(c,d): _keep.update(k=(c,d),v=_cov(cl,c,d,P))
    return _keep['v']
SW._cover=cover                                                    # the clouds are the same for all windows of a frame
def part(w,cams,box,rows,at,**k):
    """one window of the picture: the lens looks past the middle"""
    m=36; x0,y0,x1,y1=box; X0,Y0,X1,Y1=x0-m,y0-m,x1+m,y1+m; w_,h_=X1-X0,Y1-Y0; o0=SW.camera; b=World.boxes(cams,W,H,rows).astype(np.int64); b[:,:2]-=X0; b[:,2:]-=Y0; b=b.astype(np.int32)
    def cam(c,W_):
        q=o0(c,W).astype(np.float64); q[3:6]+=q[6:9]*(X0+w_/2-W/2)*q[12]-q[9:12]*(Y0+h_/2-H/2)*q[12]; return q.astype(np.float32)
    SW.camera=cam; w.boxes=lambda *a:b
    try: im=w.frame(cams,w_,h_,atlas=at,rows=rows,**k)
    finally: SW.camera=o0; del w.boxes
    return im[m:-m,m:-m]
def paste(p0,p1,B,ims):
    o=cv2.imread(p0)
    for (x0,y0,x1,y1),im in zip(B,ims):
        q=cv2.resize(im,(x1-x0,(y1-y0)*27//22),interpolation=cv2.INTER_CUBIC)[...,::-1].astype(np.float32); Y0,Y1=y0*27//22,y1*27//22; yy,xx=np.mgrid[0:q.shape[0],0:q.shape[1]].astype(np.float32); d=np.minimum(np.minimum(xx+(99 if x0==0 else 0),q.shape[1]-1-xx+(99 if x1==W else 0)),np.minimum(yy+(99 if y0==0 else 0),q.shape[0]-1-yy+(99 if y1==H else 0))); a=np.clip(d/9,0,1)[...,None]; o[Y0:Y1,x0:x1]=(o[Y0:Y1,x0:x1]*(1-a)+q*a+.5).clip(0,255).astype(np.uint8)
    cv2.imwrite(p1,o,[16,1])
MO=S+'fonts/Montserrat.ttf'
def closing(lang,NICK,VI='#b45cff',MA='#ff5ad2',X=6330,WD=3700):
    """thanks, the nick, the wish for a follow: one block of one width on the open sea"""
    a,b,c=dict(ru=('СПАСИБО','ЗА ПРОСМОТР','БУДУ РАД ПОДПИСКЕ'),en=('THANKS','FOR WATCHING','FOLLOW FOR MORE'))[lang]
    def q(t,y,wd,s,font=MO,weight=900,**k): return dict(text=t,x=X,y=y,width=wd,yaw=0,tall=1.0,z=30,space=-.01,glow=1.5,font=font,weight=weight,**{'in':s,'out':4146,'fade':12},**k)
    return [q(a,850,WD,3928),q(b,300,WD,3934),q(NICK,-370,2050,3946,font=UB,weight=700,color=VI,color2=MA),q(c,-900,WD,3961)]
if __name__=='__main__':
    n,a,b=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]); st=int(sys.argv[4]) if len(sys.argv)>4 else 1; D=f'projects/film02/tmp/{n}/'; n in ('ru','en') or os.makedirs(D+'u0',exist_ok=True); w=World(S+'world_gold'); T=time.time(); c_=0; N=len(NEW); pair=list(zip(WORDS,NEW))
    if n in ('ru','en'):
        from outro import path,E0; D='projects/film02/tmp/out/'; os.makedirs(D+n,exist_ok=True); NICK=os.environ['NICK']; old=[dict(x=6250,y=y,z=30,width=wd,font=UB,text='') for y,wd in ((1180,3550),(-120,3550),(-1330,1900))]; Q=closing(n,NICK); at,rows=words(NEW+Q); my=[x for x in NEW if x['text']=='MYLTA'][0]
        for k in range(a,b,st):
            p0=f'{D}u/{k:04d}.png'; p=f'{D}{n}/{k:04d}.png'; r=rows.copy()
            if os.path.exists(p): continue
            for i,x in enumerate(NEW+Q):
                v=1. if i<N else min(max((k-x['in'])/x['fade'],0),1)*min(max((x['out']-k)/x['fade'],0),1); r[i,16]=v*v*(3-2*v)*x.get('opacity',1)
            P=[(my,)] if 3946<k<4158 else []
            if 3928<k<4146: P+=[(x,) for x in old]+[(x,) for x in Q]
            if not P: shutil.copy2(p0,p); continue
            c0,c1=path(k-.3),path(k+.3); mv=(abs(c1['x']-c0['x'])+abs(c1['y']-c0['y']))/c0['alt']*987+abs(math.log(c1['alt']/c0['alt']))*900; sub=6 if mv<.8 else min(max(int(mv/1.6)+2,6),12); c=[path(k+((j+.5)/sub-.5)*.6) for j in range(sub)]; B=windows(c,P); paste(p0,p,B,[part(w,c,x,r,at,clouds=-.6,haze=1.1e-5,exposure=EXPO,puffs=PUFFS,drift=float(k-E0),seed=k%997) for x in B]); c_+=1
            if c_%20==0: print(n,k,'%.2fs a frame'%((time.time()-T)/c_),flush=True)
        print('DONE',n,a,b,'%.2fs a frame'%((time.time()-T)/max(c_,1))); sys.exit()
    if n=='dive': at,rows=words(NEW)
    else:
        from outro import path,E0; VI,MA='#b45cff','#ff5ad2'; NICK=os.environ['NICK']; START=os.environ.get('START','MYLTA')
        def q(t,x,y,wd,s,**k): return dict(text=t,x=x,y=y,width=wd,yaw=0,tall=1.0,z=30,space=-.02,glow=1.5,**{'in':s,'out':4146,'fade':12},**k)
        Q=[q('WHERE',6250,1180,3550,3930,font=UB,weight=800),q('NEXT?',6250,-120,3550,3938,font=UB,weight=800),q(NICK,6250,-1330,1900,3950,font=UB,weight=700,color=VI,color2=MA)]; at,rows=words(NEW+Q)
    for k in range(a,b,st):
        p=f'{D}u/{k:04d}.png'; p0=f'{D}u0/{k:04d}.png'
        if not os.path.exists(p0): shutil.copy2(p,p0)
        r=rows.copy(); t=k/60
        if n=='dive':
            for i,x in enumerate(NEW): v=min(max((x['out']-t)/x['fade'],0),1); r[i,16]=v*v*(3-2*v)*x['opacity']*(x['text'] not in EDGE)
            sub=3 if k<40 or 68<=k<98 else 14; c=[view(k+((j+.5)/sub-.5)*.6) for j in range(sub)]; P=pair if r[0,16]>0 else []; kw=dict(drift=60*t,seed=k)
        else:
            g=min(max((k-3946)/20.,0),1)*min(max((4158-k)/16.,0),1); g=g*g*(3-2*g); P=list(pair)
            for i,x in enumerate(NEW+Q):
                v=1. if i<N else min(max((k-x['in'])/x['fade'],0),1)*min(max((x['out']-k)/x['fade'],0),1); r[i,16]=v*v*(3-2*v)*x.get('opacity',1)
                if x['text'] in EDGE: u=min(max((k-3932)/14,0),1)*min(max((4146-k)/12,0),1); r[i,16]*=u*u*(3-2*u)
                if x['text']==START: r[i,10:16]=r[i,10:16]*(1-g)+np.array(GOLD*2)*g; r[i,16]+=(1-r[i,16])*g
                if i>=N and v>0: P.append((x,))
            c0,c1=path(k-.3),path(k+.3); mv=(abs(c1['x']-c0['x'])+abs(c1['y']-c0['y']))/c0['alt']*987+abs(math.log(c1['alt']/c0['alt']))*900; sub=6 if mv<.8 else min(max(int(mv/1.6)+2,6),12); c=[path(k+((j+.5)/sub-.5)*.6) for j in range(sub)]; kw=dict(drift=float(k-E0),seed=k%997)
        B=windows(c,P); paste(p0,p,B,[part(w,c,x,r,at,clouds=-.6,haze=1.1e-5,exposure=EXPO,puffs=PUFFS,**kw) for x in B]); c_+=1
        if c_%20==0: print(n,k,'%.2fs a frame'%((time.time()-T)/c_),flush=True)
    print('DONE',n,a,b,'%.2fs a frame'%((time.time()-T)/max(c_,1)))
