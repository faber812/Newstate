"""The closing words in the sky over 2027: THANKS FOR WATCHING, the nick in coloured bulbs, FOLLOW FOR MORE. words(I,F) adds their light."""
import sys,os,cv2,numpy as np; sys.path[:0]=['projects/ny27','.']
from strokes import arc,ln,even; from PIL import Image,ImageDraw,ImageFont
from film import ss
W,H=1920,1080; FT='projects/ny27/lab/fonts/'; CX=1370; T1,T2,T3=4320,4400,4480
L={'E':[ln((.54,1.),(0,1.),(0,0.),(.56,0.)),ln((0,.52),(.46,.52))],'M':[ln((0,0.),(.03,1.),(.40,.30),(.77,1.),(.80,0.))],'Q':[arc(.37,.5,.37,.5,-40,320),ln((.44,.24),(.76,-.06))],'X':[ln((0,1.),(.66,0.)),ln((.66,1.),(0,0.))],'Z':[ln((0,1.),(.62,1.),(0,0.),(.64,0.))]}
COL=np.array([[2.0,.06,.05],[1.6,.72,.12],[.05,1.3,.22],[1.6,.72,.12],[.08,.36,2.4],[1.6,.72,.12]])
def nick(text,h,step=.092,gap=.22):
    P=[];E=[];x=0.;n=0
    for c in text:
        w=max(l[:,0].max() for l in L[c])
        for l in L[c]:
            e=even(l,step); closed=np.linalg.norm(e[0]-e[-1])<step*.5; e=e[:-1] if closed else e; k=len(e); P+=[p+[x,0] for p in e]; E+=[(n+i,n+i+1) for i in range(k-1)]+([(n+k-1,n)] if closed else []); n+=k
        x+=w+gap
    P=np.array(P)*h; P[:,0]-=(x-gap)*h/2; return P,E
_t={}
def text(s,size,track,y,wg=600):
    """one line, letters spaced by hand: mask 1080p"""
    k=(s,size,y)
    if k not in _t:
        f=ImageFont.truetype(FT+'Outfit.ttf',size*2)
        try: f.set_variation_by_axes([wg])
        except Exception: pass
        w=[f.getlength(c)+track*size*2 for c in s]; I=Image.new('L',(W*2,H*2),0); d=ImageDraw.Draw(I); x=CX*2-(sum(w)-track*size*2)/2; X=[]
        for c,q in zip(s,w): d.text((x,y*2),c,font=f,fill=255,anchor='ls'); X.append(x/2); x+=q
        _t[k]=(cv2.resize(np.asarray(I,np.float32)/255,(W,H),interpolation=cv2.INTER_AREA),X)
    return _t[k]
def words(I,F,out=1.):
    xx=np.arange(W,dtype=np.float32)[None]
    for s,size,tr,y,t0 in (('THANKS FOR WATCHING',62,.085,196,T1),('FOLLOW FOR MORE',62,.085,606,T3)):
        t=F-t0
        if t<0: continue
        m,X=text(s,size,tr,y); a,b=X[0]-40,X[-1]+90; e=a+(b-a)*min((t+1)/16.,1.35); w=np.clip((e-xx)/90,0,1)*(1+.9*np.exp(-((e-xx)/60)**2)*(t<24)); I=I+(m*w)[...,None]*np.float32([1.12,1.0,.84])*1.15*out
    t=F-T2
    if t>=0:
        P,E=nick(os.environ.get('NICK','XZ'),205); Q=np.stack([CX+P[:,0],496-P[:,1]],1); from night import discs; C=np.zeros((H,W),np.float32); o=(P[:,0]-P[:,0].min())/np.ptp(P[:,0]); lv=np.clip((t-o*16)/2.5,0,1); lv=lv*(1+1.4*np.exp(-np.maximum(t-o*16-2,0)/6.)*(lv>0)); lv*=(1+.22*np.exp(-(t%40)/9.))*out
        for a,b in E: cv2.line(C,tuple(int(v*8) for v in Q[a]),tuple(int(v*8) for v in Q[b]),.75*float(min(t/4.,1)),2,cv2.LINE_AA,3)
        I=I*(1-C[...,None]); c=COL[np.arange(len(Q))%len(COL)]; G=np.zeros((H,W,3),np.float32); x,y=Q[:,0].astype(np.float32),Q[:,1].astype(np.float32); one=np.ones(len(Q),np.float32); discs(G,x,y,one*6.6,one*6.6,(c*lv[:,None]*1.7).astype(np.float32),one); discs(G,x,y,one*3.0,one*3.0,(np.ones((len(Q),3))*lv[:,None]*.9).astype(np.float32),one); I=I+G
    return I
if __name__=='__main__':
    from comp import look
    y=np.mgrid[:H,:W][0]/H; B=(np.stack([.018+.01*y,.032+.03*y,.075+.04*y],-1)).astype(np.float32); O=[]
    for F in (4328,4410,4560): O.append(cv2.resize(look(words(B.copy(),F))[20:660,860:1880,::-1],None,fx=.8,fy=.8,interpolation=cv2.INTER_AREA))
    cv2.imwrite('projects/ny27/tmp/v0.jpg',np.vstack(O),[1,92])
