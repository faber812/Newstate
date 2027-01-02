"""World without interface and the interface as a layer, frame by frame.  python wash.py A|B a b [step]  -> cl/<A|B>/w_fffff.png, t_fffff.npz ;  with 'show f f f' a sheet instead"""
import sys,os,cv2,numpy as np; sys.path[:0]=['projects/edit04','.']
from sheet import rd
from clean import SH
from pm import patch
E3=lambda n:cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(n,n))
TAG={'A':{1810:(1016,390),1846:(1235,515),1862:(1290,560),1926:(1381,852),1933:(1320,640),1940:(1311,580),1955:(1381,557),1970:(1354,537),1985:(1340,500),2000:(1358,450),2036:(1380,330)},'B':{}}
def setup(nm):
    z=np.load(f'projects/edit04/cl/mask_{nm}.npz'); m=z['m'].copy(); T=z['T'].astype(np.float32); C=z['C'].astype(np.float32); big=z['big']
    # a stroke counts only as part of the interface's known places: lone dots in the scenery are scenery
    zone=cv2.dilate(big.astype(np.uint8),np.ones((9,9),np.uint8)); zone[0:135,600:1330]=1; zone[150:400,1835:1905]=1; zone[930:1080,120:1320]=1; zone[950:1070,1640:1800]=1; zone[430:620,60:580]=1; zone[400:660,850:1080]=1; zone[790:925,915:1180]=1
    for n,x0,x1,y0,y1 in SH[nm]['boxes']: zone[y0-12:y1+12,x0-12:x1+12]=1
    for x0,x1,y0,y1 in SH[nm]['solid']: zone[y0-6:y1+6,x0-6:x1+6]=1
    m&=zone; n,lab,st,_=cv2.connectedComponentsWithStats(m,connectivity=8); small=st[:,4]<6; m[small[lab]]=0
    TT=np.where(big>0,T,1.).astype(np.float32); CC=np.where((big>0)[...,None],C,0).astype(np.float32); ring=np.zeros_like(m)
    for n,x0,x1,y0,y1 in SH[nm]['boxes']:
        t=z['T_'+n]; B=z['B_'+n].astype(np.float32); k=np.zeros_like(m); k[y0+2:y1-2,x0:x1]=1; s=cv2.GaussianBlur(k.astype(np.float32),(0,0),3.); full=np.ones(1920,np.float32); full[x0:x1]=t; full[:x0]=t[0]; full[x1:]=t[-1]; tt=1-(1-full)[None]*s; TT=np.where(s>.01,tt,TT); CC=np.where((s>.01)[...,None],(1-tt)[...,None]*B,CC); ring|=((s>.06)&(s<.94)&((1-full)[None]>.12)).astype(np.uint8)
    if nm=='B': TT[436:600,110:580]=1; CC[436:600,110:580]=0; m[436:600,110:580]=0
    hard=cv2.dilate(m,E3(5)); hard|=(TT<.13).astype(np.uint8); hard[0:88,612:1312]=1; hard[0:44,880:1420]=1; hard[530:618,62:300]=1
    hard=hard.copy(); soft=hard.copy()
    if nm=='A': hard[652:760,706:1216]=1; hard[440:594,112:560]=1
    for x0,x1,y0,y1 in SH[nm]['solid']: hard[y0:y1,x0:x1]=1
    hard[1008:1066,120:690]|=cv2.dilate(m,E3(9))[1008:1066,120:690]
    return dict(T=TT,C=CC,hard=hard,ring=ring,m=m,soft=soft)
def moving(nm,n,f):
    """marks that slide over the screen: sight, arc of the shot, name tags"""
    h=cv2.cvtColor(f,cv2.COLOR_BGR2HSV); k=np.zeros(f.shape[:2],np.uint8)
    pink=((h[...,0]>140)&(h[...,0]<160)&(h[...,1]>120)).astype(np.uint8); pink[:,:820]=0; pink[:,1110:]=0; pink[:400]=0; pink[670:]=0; k|=pink
    o=((h[...,0]>5)&(h[...,0]<18)&(h[...,1]>150)&(h[...,2]>170)).astype(np.uint8); o[260:]=0; o[:,:820]=0; o[:,1080:]=0; k|=cv2.dilate(o,E3(9)) if nm=='A' else 0
    y=((h[...,0]>18)&(h[...,0]<32)&(h[...,1]>140)&(h[...,2]>150)).astype(np.uint8); y[60:]=0; y[:,:850]=0; y[:,1400:]=0; k|=cv2.dilate(y,E3(15))
    w=((h[...,1]<60)&(h[...,2]>190)).astype(np.uint8); w=cv2.morphologyEx(w,cv2.MORPH_TOPHAT,E3(9)); w[100:]=0; w[:,:600]=0; w[:,1340:]=0; k|=w
    k=cv2.dilate(k,E3(5)); t=TAG[nm]
    if t: a=sorted(t); x=int(np.interp(n,a,[t[q][0] for q in a])); yy=int(np.interp(n,a,[t[q][1] for q in a])); k[max(yy-52,0):yy+62,x-72:x+112]=1
    return k
def fill(img,bad):
    """holes: first everything smooth from the edges inwards, then the fine detail of Telea where the hole is thin"""
    w=(bad==0).astype(np.float32); P=[(img*w[...,None],w)]
    while min(P[-1][1].shape)>6: a,b=P[-1]; P.append((cv2.pyrDown(a),cv2.pyrDown(b)))
    o=P[-1][0]/np.maximum(P[-1][1],1e-4)[...,None]
    for a,b in P[-2::-1]: u=cv2.resize(o,(a.shape[1],a.shape[0]),interpolation=cv2.INTER_LINEAR); g=np.clip(b*1.6,0,1)[...,None]; o=(a/np.maximum(b,1e-4)[...,None])*g+u*(1-g)
    return np.where((bad>0)[...,None],o,img)
def unblend(nm,n,f,S):
    """the scene under the see-through parts + mask of what stays unknown"""
    x=f.astype(np.float32); T,C=S['T'],S['C']; w=np.clip((x-C)/np.maximum(T,.18)[...,None],0,255); d=cv2.bilateralFilter(w,7,26,5); w=np.where((T<.5)[...,None],d,w); mv=moving(nm,n,f); bad=((S['hard']>0)|(S['ring']>0)|(mv>0)).astype(np.uint8)
    if nm=='A' and n>=1960: bad[440:600,0:600]=1
    if nm=='A' and n>=1974: bad[440:690,60:600]=1; bad[750:960,830:1240]=1
    if nm=='B': bad[348:424,706:1132]=1; bad[1024:1056,690:1230]=1
    heal=np.zeros_like(bad)
    if nm=='B' and n<2646: q=np.load('projects/edit04/cl/heal2.npz'); heal=(q['m']|q['d']).astype(np.uint8); bad|=heal; bad[348:424,690:(1330 if n>2604 else 1132)]=1          # the healing clock, its words and its button
    own=((S['soft']>0)|(S['ring']>0)|(mv>0)|(heal>0))
    return np.clip(w,0,255).astype(np.uint8),np.where(own&(bad>0),255,bad*150).astype(np.uint8)
if __name__=='__main__':
    nm=sys.argv[1]; S=setup(nm); os.makedirs(f'projects/edit04/cl/{nm}',exist_ok=True)
    for r in sys.argv[2:]:
        a,b,st=map(int,r.split(':'))
        for n,f in rd(a,b,st,1920,1080): w,bad=unblend(nm,n,f,S); cv2.imwrite(f'projects/edit04/cl/{nm}/u_{n:05d}.png',w,[cv2.IMWRITE_PNG_COMPRESSION,1]); cv2.imwrite(f'projects/edit04/cl/{nm}/b_{n:05d}.png',bad); print(n,end=' ',flush=True)
