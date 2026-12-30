"""The captions of kills 1 and 2 lie on the minimap and the weapon box and the recorder has smeared them. The same words are written again with the game's own letters, cut out of the
captions of the later kills (averaged over the time they stand still); a capital that no caption has is drawn with the same pen. -> tmp/cap/c12.npz: red, c1, c2 = letters 0..1, four times larger, baseline in row 39.4*4.
Needs lab/t/capsrc.npz (one averaged caption per kill, 90 rows, the text from row 18) and feed2.npy (a line of the feed)."""
import sys,cv2,numpy as np
S='projects/film02/lab/t/'; K=4; BASE=39.4; D=np.load(S+'capsrc.npz')
st=lambda a,b,x:(lambda t:t*t*(3-2*t))(np.clip((x-a)/(b-a),0,1))
def ink(g,hi=96):
    """luminance -> how much of the pixel is letter, four times larger"""
    g=g.astype(np.float32); bg=cv2.GaussianBlur(cv2.morphologyEx(g,cv2.MORPH_OPEN,np.ones((13,13),np.uint8)),(0,0),4); d=np.maximum(g-bg,0); m=cv2.dilate(d,np.ones((21,31),np.uint8)); m=cv2.GaussianBlur(m,(0,0),7)+14; a=cv2.resize(d/m,None,fx=K,fy=K,interpolation=cv2.INTER_CUBIC); return a
SRC={n:ink(D[n][18:72].mean(-1)) for n in ('c3','c4','c8','c10','c13')}
f=np.load(S+'feed2.npy').mean(-1); q=25.6/20.4; f=cv2.resize(f,None,fx=q,fy=q,interpolation=cv2.INTER_CUBIC); y=int(round(31.8*q-BASE)); f=f[y:] if y>=0 else np.pad(f,((-y,0),(0,0)),'edge'); f=np.pad(f,((0,54),(0,0)),'edge')[:54]; SRC['feed']=ink(f)
def g(n,a,b,lo=.34,hi=.74):
    if n=='feed': a,b=a*q,b*q
    return st(lo,hi,SRC[n][:,int(round(a*K)):int(round(b*K))])
def F():
    p=g('c13',524.2,535.4).copy(); w=p.shape[1]; t=int(13.7*K); m=int(27.6*K); p[t+int(4.2*K):m-int(1.2*K),int(6.2*K):]=0; p[m-int(1.2*K):,int(9.6*K):]=0; return p[:,:w-1]
def G():
    p=g('c13',333.2,344.8).copy(); t=int(13.7*K); m=int(26.4*K); p[t+int(5.6*K):m,int(6.4*K):]=0; p[m:m+int(3.*K),int(5.9*K):int(10.6*K)]=1; return p
SP=5.6; H=25.6; TH=2.9
def strokes(w,*L):
    """a capital drawn with the pen of this font: polylines in (x 0..1 of the width, y 0..1 of the cap height)"""
    q=8; a=np.zeros((54*q,int((w+TH+1)*q)),np.uint8); y0=(BASE-H+TH/2)*q; h=(H-TH)*q; x0=(TH/2+.5)*q
    for P in L: cv2.polylines(a,[np.int32([[x0+x*(w-TH*0)*q,y0+y*h] for x,y in P])],False,255,int(TH*q),cv2.LINE_AA)
    return cv2.GaussianBlur(cv2.resize(a,(a.shape[1]*K//q,54*K),interpolation=cv2.INTER_AREA).astype(np.float32)/255,(0,0),.7)
W=6.9
CAP={'О':(W,[(0,0),(1,0),(1,1),(0,1),(0,0)]),'Т':(W,[(-.12,0),(1.12,0)],[(.5,0),(.5,1)]),'Р':(W,[(0,1),(0,0),(1,0),(1,.55),(0,.55)]),'Я':(W,[(1,1),(1,0),(0,0),(0,.5),(1,.5)],[(.5,.5),(0,1)]),'Д':(W+1.6,[(-.06,1.13),(-.06,.93),(1.06,.93),(1.06,1.13)],[(.1,.93),(.24,0),(.88,0),(.88,.93)]),
 'У':(W,[(0,0),(.5,.62)],[(1,0),(.42,.8),(.2,1)]),'Н':(W,[(0,0),(0,1)],[(1,0),(1,1)],[(0,.48),(1,.48)]),'И':(W,[(0,0),(0,1),(1,0),(1,1)]),'Ч':(W,[(0,0),(0,.5),(1,.5)],[(1,0),(1,1)]),'Ж':(W+3.6,[(.5,0),(.5,1)],[(0,0),(.46,.48),(0,1)],[(1,0),(.54,.48),(1,1)]),'Е':(W-.6,[(1,0),(0,0),(0,1),(1,1)],[(0,.49),(.9,.49)]),
 'В':(W,[(0,0),(.92,0),(1,.08),(1,.4),(.9,.48),(1,.56),(1,.92),(.92,1),(0,1),(0,0)],[(0,.48),(.9,.48)]),'Ы':(W+2.4,[(0,0),(0,1),(.56,1),(.56,.48),(0,.48)],[(1,0),(1,1)]),'8':(W,[(0,0),(1,0),(1,1),(0,1),(0,0)],[(0,.48),(1,.48)]),'S':(W,[(1,.17),(1,0),(0,0),(0,.48),(1,.48),(1,1),(0,1),(0,.83)]),'L':(W-.8,[(0,0),(0,1),(1,1)]),'K':(W+.4,[(0,0),(0,1)],[(1,0),(.12,.5),(1,1)]),
 '1':(2.6,[(0,.16),(1,0),(1,1)]),'3':(W,[(0,0),(1,0),(1,1),(0,1)],[(.25,.49),(1,.49)]),'F':(W-.4,[(0,1),(0,0),(1,0)],[(0,.5),(.86,.5)]),'G':(W,[(1,.2),(1,0),(0,0),(0,1),(1,1),(1,.52),(.55,.52)])}
def line(*G_):
    """glyphs one after the other; a number is a gap in pixels"""
    o=[]
    for q in G_:
        if isinstance(q,(int,float)): o.append(np.zeros((54*K,int(q*K)),np.float32)); continue
        q=strokes(*CAP[q]) if isinstance(q,str) else q.copy(); o.append(q)
    a=np.concatenate(o,1); a[:10*K]=0; a[int(47.5*K):]=0; return a
# one line per letter that is needed: which caption it is cut from, and from which to which column, e.g.
#   t=lambda:g('c10',299.4,305.6); e=lambda:g('c13',170.9,180.4); ...
# then the lines are set letter by letter with the gaps of the original between them, REST being the words all captions share:
YOU=[x for c in 'ВЫ' for x in (c,.6)]; REST=g('c13',108.6,250.8); USE=g('c13',391.6,491.9)
def caption(name,weapon): return line(*YOU,3.8,REST,SP,*name,.8,USE,SP-1,*weapon)
c1=caption(['Т',.4,'Е',.5,'S',.4,'Т'],['S',.5,'L',.3,'8']); c2=caption(['Т',.4,'Е',.5,'S',.4,'Т',.6,'1'],['S',.5,'L',.3,'8'])       # put the real names here, they stay in projects/
red=line(*[x for c in 'ОТРЯД' for x in (c,.5)],SP,*[x for c in 'УНИЧТОЖЕН' for x in (c,.5)])
n=max(c1.shape[1],c2.shape[1],red.shape[1]); cv2.imwrite(S+'caps12.jpg',np.vstack([np.pad(a,((0,8),(0,n-a.shape[1]))) for a in (red,c1,c2)])*255); print([a.shape[1]/K for a in (red,c1,c2)]); np.savez_compressed('projects/film02/tmp/cap/c12.npz',red=red,c1=c1,c2=c2)
