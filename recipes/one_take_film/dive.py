"""The camera leaves the man and flies through an opening of the game into the next fight; the interface stays where it is.
dive.py prep name | still name out.jpg F... | run name part/n"""
import sys,os,cv2,numpy as np; sys.path[:0]=['projects/bad05','projects/edit04','.']
from foot import scene,put,frame,FEED,CAP,OP
from sheet import rd
import lead
P='/home/user/Newstate/projects/bad05/'; W,H=1920,1080; RY=1080/884; f0=1004.
sm=lambda x:(lambda u:u*u*(3-2*u))(float(np.clip(x,0,1)))
# k: recorded frame that is flown through; poly: its opening; z: distance of the opening (the man is at 1); off: next scene; cut: texts to take out of the picture
J={
 'wreck':dict(k=2355,F0=1162,F1=1176,off=1247,z=4.2,grow=1.6,near=1.,an=(960,470),lin=.8,poly=[(1016,391),(1130,389),(1243,392),(1246,430),(1240,476),(1120,474),(992,468),(1000,440)],feed=False,cut=[(930,440,1000,500),(880,520,1030,560),(385,430,490,660)],bcut=[(925,505,995,575),(1160,590,1440,645)],side=(0,-.16)),
 'door':dict(k=2604,F0=1357,F1=1376,off=1290,z=3.4,near=1.,an=(985,330),poly=[(716,-40),(998,-40),(1006,470),(752,480)],mirror=(1060,1330,140),soft=.30,cut=[(1060,250,1330,640),(860,460,1030,660),(1180,595,1460,645),(760,520,830,620)],cap=(656,666,1264,740),side=(0,-.05)),
 'bridge':dict(k=3793,F0=1950,F1=1974,off=1902,z=34.,near=1.,an=(920,300),box=(918,322,1.0,2.35,1.9),poly=[(873,279),(963,279),(966,322),(869,322)],cut=[(1320,420,1380,500),(820,770,1160,870),(945,480,975,530),(1030,532,1070,562),(850,532,890,562)],src=(0,215,960,540),cap=(740,768,1170,875),side=(0,-.3)),
 'window':dict(k=4285,F0=2383,F1=2411,off=1959,bmin=4370,lead=(4370,4.),z=9.,near=1.3,an=(900,480),poly=[(941,191),(1015,193),(1015,282),(941,281)],cut=[(470,470,760,560),(560,735,1340,870),(900,740,1160,1000),(1590,840,1780,1060),(130,70,360,170),(1180,480,1420,660),(1030,500,1160,660)],cap=(590,720,1340,880),side=(0,0),capu=(.16,.24),top='rep',planes=[[(592,-2),(1086,-2),(1084,372),(600,362)]]),
 'exit':dict(k=4775,F0=2816,F1=2836,off=1994,z=5.,near=1.,an=(960,400),poly=[(1075,-40),(1196,-40),(1166,334),(1076,346)],cut=[(1180,0,1300,40)],cap=(656,675,1284,745),side=(0,0),top='rep',planes=[[(0,-2),(1440,-2),(1440,280),(690,480),(640,300),(560,270),(300,440),(0,640)],[(1440,-2),(1922,-2),(1922,445),(1440,280)]]),
 'bunk':dict(k=5416,F0=3374,F1=3400,off=0,end=True,Q=230,z=3.3,near=1.,an=(600,330),poly=None,soft=.22,cut=[(1076,314,1290,442),(1222,246,1290,324),(1160,584,1442,648),(1200,62,1290,136),(1286,0,1364,34),(330,400,446,650),(1668,4,1724,50),(1836,110,1896,360),(936,460,984,620),(900,520,1030,556),(1040,470,1136,540),(962,738,1262,852)],src=[(0,0,560,104),(0,112,362,540),(462,112,650,540),(560,0,960,260)],cap=(730,738,1262,852),capu=(.04,.14),feedu=.42,side=(0,.05)),
}
import bunk
J['bunk']['poly']=[tuple(map(float,q)) for q in bunk.POLY]
def region(h,m,b):
    """fill the holes with pieces of one part of the picture only"""
    from pm import patch
    if isinstance(b,list):
        for q in b[:-1]:
            x0,y0,x1,y1=q
            if m[y0:y1,x0:x1].any(): h=h.copy(); m=m.copy(); h[y0:y1,x0:x1]=patch(h[y0:y1,x0:x1].copy(),m[y0:y1,x0:x1].copy(),110,60); m[y0:y1,x0:x1]=0
        b=b[-1]
    x0,y0,x1,y1=b; o=h.copy(); o[y0:y1,x0:x1]=patch(h[y0:y1,x0:x1].copy(),m[y0:y1,x0:x1].copy(),110,60); M=m.copy(); M[y0:y1,x0:x1]=0
    return patch(o,M,110,60) if M.any() else o
def prep(n):
    import dep; from pm import patch
    j=J[n]; s,op=scene(j['k'],feed=j.get('feed',True),cap=False,extra=[(948,468,974,612),(872,530,1048,552),(513,803,622,907),(1298,924,1500,1032),(156,655,256,755),(458,938,542,1022)]+j['cut']+([j['cap']] if 'cap' in j and n!='bunk' else [])); 
    if n=='bunk': s,op,top=bunk.plate(s,op); np.save(P+'pl/dv_bunk_top.npy',top.astype(np.float32))
    if 'mirror' in j:
        x0,x1,w=j['mirror']; x=np.arange(x0,x1); t=(x1-1-x)%(2*w); xs=x1+2+np.where(t<w,t,2*w-1-t); y0,y1=250,592; s[y0:y1,x0:x1]=s[y0:y1][:,xs]; op[y0:y1,x0:x1]=0
    h=cv2.resize(s,(960,540),interpolation=cv2.INTER_AREA).astype(np.float32); m=(cv2.resize(op*255,(960,540),interpolation=cv2.INTER_AREA)>0).astype(np.uint8); r=patch(h,m,110,60) if 'src' not in j else region(h,m,j['src']); R=cv2.resize(r,(W,H),interpolation=cv2.INTER_CUBIC); e=cv2.GaussianBlur(cv2.dilate(op,np.ones((5,5),np.uint8)).astype(np.float32),(0,0),2)[...,None]; o=np.clip(s*(1-e)+R*e,0,255).astype(np.uint8); cv2.imwrite(P+f'pl/dv_{n}.png',o)
    d,_=dep.fine(o[...,::-1].copy(),518,(2,3),2); d=cv2.resize(d,(960,540),interpolation=cv2.INTER_CUBIC); np.save(P+f'pl/dv_{n}.npy',d.astype(np.float32)); v=cv2.applyColorMap((np.clip(d/np.percentile(d,99.5),0,1)**.6*255).astype(np.uint8),cv2.COLORMAP_TURBO); q=cv2.resize(o,(960,540),interpolation=cv2.INTER_AREA); cv2.polylines(q,[np.int32(np.float32(j['poly'])/2)],True,(0,255,255),1); cv2.imwrite(P+f'tmp/dv_{n}.jpg',np.vstack([q,v]),[1,90]); print(n,'depth',np.percentile(d,[1,10,50,90,99]).round(2),flush=True)
def nextpic(k):
    """the recorded picture and the same one without its buttons; map and texts stay in it, they land on their places at the end"""
    f=frame(k); S,_=scene(k,f); e=cv2.GaussianBlur(cv2.dilate((OP>.5).astype(np.uint8),np.ones((3,3),np.uint8)).astype(np.float32),(0,0),1)[...,None]; return f,S*(1-e)+f*e
def dress(o,rec,f,u,j):
    """the interface over a flight: rec = recorded picture before it, f = picture of the next place, u 0..1"""
    t=sm((u-.45)/.25); fa=1-sm((u-(j.get('feedu',.22)-.22))/.22); r=rec*(1-t)+f*t
    # the interface: buttons and the map stay, texts go and come
    from foot import T,C,OP
    st=(OP<.5)[...,None]; o=np.where(st,o*T[...,None]+C,o); m=np.zeros((H,W),np.float32); m[OP>.5]=fa; x0,y0,x1,y1=FEED; m[y0:y1,x0:x1]=fa; m=cv2.GaussianBlur(m,(0,0),2)
    import capm
    if j['name'] in capm.CAPS:
        c0,c1=j.get('capu',(.50,.25)); w=1-sm((u-c0)/c1); A,S_=capm.matte(j['name'],rec); m=m[...,None]; o=o*(1-m)+rec*m; o=o*(1-(S_*w)[...,None]); m=A*w
    elif 'cap' in j: x0,y0,x1,y1=j['cap']; q=np.zeros((H,W),np.float32); c0,c1=j.get('capu',(.50,.25)); q[y0:y1,x0:x1]=1-sm((u-c0)/c1); m=np.maximum(m,cv2.GaussianBlur(q,(0,0),1))
    m=m[...,None]; o=o*(1-m)+rec*m; q=np.zeros((H,W),np.float32); q[826:1046,733:878]=1; q=cv2.GaussianBlur(q,(0,0),.7)[...,None]; o=o*(1-q)+r*q; e=sm((u-.79)/.13); return o*(1-e)+f*e
class Dive:
    def __init__(s,n,K=6):
        import mesh; s.m=mesh; s.newb=True; s.j=j=J[n]; j['name']=n; s.n=n; s.K=K; s.pl=cv2.imread(P+f'pl/dv_{n}.png'); s.lamps=None
        if n=='bridge': import brl; s.pl=brl.plate(s.pl); s.lamps=brl.Flight(j['box'],j['z'])
        d=np.load(P+f'pl/dv_{n}.npy') if 'box' not in j else np.ones((540,960),np.float32); pg=np.float32(j['poly'])
        flat=[]
        for pl in j.get('planes',[]):          # a house wall is flat: inverse distance of a plane is linear in the picture
            q=np.zeros((540,960),np.uint8); cv2.fillPoly(q,[np.int32(np.float32(pl)/2)],1); e=cv2.erode(q,np.ones((9,9),np.uint8)); g=np.zeros_like(q); cv2.fillPoly(g,[np.int32(pg/2)],1); e&=1-cv2.dilate(g,np.ones((9,9),np.uint8)); y,x=np.nonzero(e); c=np.linalg.lstsq(np.stack([x,y,np.ones(len(x))],1).astype(np.float64),d[y,x].astype(np.float64),rcond=None)[0]; r=np.abs(d[y,x]-(c[0]*x+c[1]*y+c[2])); ok=r<np.percentile(r,80); c=np.linalg.lstsq(np.stack([x,y,np.ones(len(x))],1)[ok].astype(np.float64),d[y,x][ok].astype(np.float64),rcond=None)[0]; yy,xx=np.nonzero(q); d=d.copy(); d[yy,xx]=c[0]*xx+c[1]*yy+c[2]; tp=[v[0]/2 for v in pl if v[1]<=0]; flat.append((c,min(tp),max(tp)) if len(tp)>1 else None)
        q=np.zeros((540,960),np.uint8); cv2.fillPoly(q,[np.int32(pg/2)],1); ring=(cv2.dilate(q,np.ones((9,9),np.uint8))>0)&(q==0); do=np.median(d[ring]); dn=np.percentile(d,99.7)          # inverse distance: 1/near at the man, 1/z at the opening
        a=(1/j['near']-1/j['z'])/max(dn-do,1e-3); inv=np.clip((d-do)*a+1/j['z'],1/60,2.); inv[q>0]=np.minimum(inv[q>0],1/j['z'])
        if 'box' in j: xv,yv,h,w,t=j['box']; y,x=np.mgrid[0:540,0:960].astype(np.float32)*2+1; inv=np.maximum.reduce([(y-yv)/(f0*RY*h),np.abs(x-xv)/(f0*w),(yv-y)/(f0*RY*t),np.full((540,960),1/j['z'],np.float32)]).astype(np.float32)
        s.inv=inv; Q=j.get('Q',160); iv=cv2.copyMakeBorder(inv.astype(np.float32),Q,Q,Q,Q,cv2.BORDER_REPLICATE); iv=np.where(np.pad(np.zeros_like(inv),Q,constant_values=1)>0,cv2.GaussianBlur(iv,(0,0),6),iv); iv=s.walls(iv,flat,Q,a,do,j) if n=='exit' else iv; u=(np.arange(960+2*Q)-Q+.5)*2; v=(np.arange(540+2*Q)-Q+.5)*2; u,v=np.meshgrid(u,v); z=1/np.maximum(iv,1/70); s.G=np.stack([(u-W/2)/f0*z,(v-H/2)/(f0*RY)*z,z],-1).astype(np.float32); s.UV=np.stack([u-.5+2*Q,v-.5+2*Q],-1).astype(np.float32); s.ok=np.ones(iv.shape,bool); ray=np.stack([(pg[:,0]-W/2)/f0,(pg[:,1]-H/2)/(f0*RY),np.ones(len(pg))],-1); s.X=ray*j['z']; s.X0=s.X.mean(0); s.N=j['F1']-j['F0']; s.pic=cv2.copyMakeBorder(s.pl,2*Q,2*Q,2*Q,2*Q,cv2.BORDER_REFLECT_101).astype(np.float32)
        if j.get('top')=='rep': b=2*Q; t=cv2.copyMakeBorder(s.pl[2:],b,0,b,b,cv2.BORDER_REFLECT_101)[b:b+1].astype(np.float32); t=cv2.GaussianBlur(t,(0,0),1.2); s.pic[:b+2]=t
        if n=='bunk': s.pic[:2*Q]=np.load(P+'pl/dv_bunk_top.npy')
        g=cv2.copyMakeBorder(s.pl,2,2,2,2,cv2.BORDER_REPLICATE); s.B={}
    def walls(s,iv,flat,Q,a,do,j):
        """flat walls go on above the picture instead of bending"""
        iv=iv.copy()
        for q in flat:
            if q is None: continue
            c,x0,x1=q; x0=-Q if x0<=1 else int(x0); x1=960+Q if x1>=959 else int(x1); yy,xx=np.mgrid[-Q:1,x0:x1]; v=np.clip((c[0]*xx+c[1]*yy+c[2]-do)*a+1/j['z'],1/60,2.); iv[0:Q+1,x0+Q:x1+Q]=v
        return iv
    def cam(s,u):
        """u 0..1: place and turn of the camera"""
        j=s.j; X=s.X0; L=np.linalg.norm(X); a=j.get('lin',0); v=u/.80; e=min(a*v+(1-a)*v**2.3,1.02) if u<.82 else 1.02; c=X*e+np.array([j['side'][0],j['side'][1],0])*np.sin(np.pi*min(u/.8,1)); ax,ay=j['an']; w=sm(u/.72); q=np.array([(ax-W/2)/f0,(ay-H/2)/(f0*RY),1.]); q/=np.linalg.norm(q)
        # at the end the middle of the opening has come to the point `an` of the picture
        from scipy.spatial.transform import Rotation as Ro
        yaw=np.arctan2(X[0],X[2])-np.arctan2(q[0],q[2]); pit=np.arcsin(-X[1]/L)-np.arcsin(-q[1]); R=Ro.from_euler('yx',[yaw*w,pit*w]).as_matrix(); return c,R.T
    def one(s,u,Bp,q=1):
        """(the place flown through)*(1-m), 1-m, the next place;  q=2: half size"""
        w,h,f=W//q,H//q,f0/q; C,R=s.cam(u); RE=s.cam(1.)[1]; zb,ub,vb=s.m.draw(s.G,s.ok,s.UV,C,R,f,w,h,RY,jump=1e9); hit=zb>0; o=cv2.remap(s.pic,ub,vb,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
        K=np.array([[f0,0,W/2-.5],[0,f0*RY,H/2-.5],[0,0,1]]); M=K@RE@R.T@np.linalg.inv(K); zo=1+.22*(1-u)**1.6; c=np.array(s.j['an'],float); A=np.array([[zo,0,c[0]*(1-zo)],[0,zo,c[1]*(1-zo)],[0,0,1]]); b=cv2.warpPerspective(Bp,A@np.linalg.inv(M)@(lead.back(s.j['lead'][0],max(s.N+1-u*(s.N+1),0),s.j['lead'][1]) if 'lead' in s.j else np.eye(3)),(W,H),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE) if s.newb else None
        gr=1+s.j.get('grow',.5)*sm((u-.45)/.33); p3=(s.X0+(s.X-s.X0)*gr-C)@R.T; near=.03
        if (p3[:,2]<near).sum()*2>=len(p3): m=np.ones((h,w),np.float32)
        else:
            V=[]
            for a,bb in zip(p3,np.roll(p3,-1,0)):
                if a[2]>=near: V.append(a)
                if (a[2]>=near)!=(bb[2]>=near): t=(near-a[2])/(bb[2]-a[2]); V.append(a+(bb-a)*t)
            V=np.array(V); p=np.stack([w/2+f*V[:,0]/V[:,2],h/2+f*RY*V[:,1]/V[:,2]],-1); m=np.zeros((h,w),np.uint8); cv2.fillPoly(m,[np.int32(np.clip(p,-3e5,3e5)*16)],255,cv2.LINE_AA,4); m=m.astype(np.float32)/255
            zo_=1/np.maximum(np.median(p3[:,2]),near); m*=1-np.clip((zb/zo_-1.18)/.12,0,1)*hit
        m=np.where(hit,m,1. if u>.40 else m).astype(np.float32); m=m*sm(u/s.j['soft']) if 'soft' in s.j else m; return o*(1-m[...,None]),1-m,b
    def bpic(s,F):
        k=max(F+s.j['off'],s.j.get('bmin',0))
        if 'lead' in s.j: q,t=s.j['lead']; return lead.pic(q,s.j['F1']-F,t,cv2.BORDER_REPLICATE)[0],lead.still(q)[1]
        if k not in s.B:
            s.B={k:tuple(cv2.imread(P+f'end/p/{F}{t}.jpg').astype(np.float32) for t in ('','_n')) if s.j.get('end') else nextpic(k)}
        return s.B[k]
    def frame(s,F):
        j=s.j; f,Bp=s.bpic(F); un=lambda t:float(np.clip((F-j['F0']+1+t*.8-.4)/(s.N+1),0,1)); c0,c1=s.cam(un(0))[0],s.cam(un(1))[0]; L=np.linalg.norm(s.X0); d=[max(L-c@s.X0/L,.02) for c in (c0,c1)]; go=np.log(max(d)/min(d)); q=2 if go>.30 else 1; K=int(np.clip(go*600/(8 if q==1 else 9),s.K,s.K*(5 if q==2 else 2))); oa=al=ob=0; nb=0
        for i in range(K):
            s.newb=i%max(K//6,1)==0; a_,m_,b_=s.one(un((i+.5)/K),Bp,q); oa=oa+a_; al=al+m_
            if b_ is not None: ob=ob+b_; nb+=1
        oa,al=oa/K,al/K
        if q==2: oa=cv2.resize(oa,(W,H),interpolation=cv2.INTER_LINEAR); al=cv2.resize(al,(W,H),interpolation=cv2.INTER_LINEAR)
        o=oa+ob/nb*(1-al[...,None])
        if s.lamps: o=np.minimum(o,255)+s.lamps.trail([s.cam(un((i+.5)/320)) for i in range(320)])*al[...,None]
        rec=frame(j['k']) if s.K and not hasattr(s,'recA') else s.recA; s.recA=rec; u=(F-j['F0']+1)/(s.N+1);
        return dress(o,rec,f,u,j)
if __name__=='__main__':
    a,n=sys.argv[1:3]
    if a=='prep': prep(n)
    elif a=='still':
        D=Dive(n,5); O=[]
        for F in map(int,sys.argv[4:]): q=cv2.resize(np.clip(D.frame(F),0,255).astype(np.uint8),(640,360),interpolation=cv2.INTER_AREA); cv2.putText(q,str(F),(8,350),0,.8,(0,255,255),2); O.append(q)
        while len(O)%3: O.append(O[0]*0)
        cv2.imwrite(sys.argv[3],np.vstack([np.hstack(O[i:i+3]) for i in range(0,len(O),3)]),[1,90])
    else:
        D=Dive(n,11); p,q=(int(v) for v in sys.argv[3].split('/'))
        for F in range(J[n]['F0']+p,J[n]['F1'],q): cv2.imwrite(P+f'f/{F:05d}.jpg',np.clip(D.frame(F),0,255).astype(np.uint8),[1,97,cv2.IMWRITE_JPEG_SAMPLING_FACTOR,0x111111])
        print('DIVEDONE',n,p,flush=True)
