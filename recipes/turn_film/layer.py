"""The interface of a live frame as a layer (cover + colour) that can lie still over a world that turns: what differs from the cleaned picture is interface.
python layer.py A|B out frames...  -> the layer over grey"""
import sys,os,cv2,numpy as np; sys.path[:0]=['projects/edit04','.']
from wash import setup,E3
ss=lambda a,b,x:(lambda q:q*q*(3-2*q))(np.clip((x-a)/(b-a),0,1))
BOX={'A':{'feed':(440,596,112,566),'cap':(646,766,690,1340)},'B':{'msg':(340,432,640,1340),'feed':(360,620,40,590)}}
class Lay:
    def __init__(s,nm):
        s.nm=nm; S=setup(nm); s.T,s.C,s.m=S['T'],S['C'],S['m']; s.near=cv2.dilate(((s.m>0)|(S['hard']>0)).astype(np.uint8),E3(7))>0
        b=(s.T<.985); s.plate=b
    def parts(s,x,w,letters=()):
        """cover 0..1 and premultiplied colour of the interface of live frame x over its cleaned picture w"""
        T,C=s.T,s.C; x=x.astype(np.float32); w=w.astype(np.float32); d=np.abs(x-(w*T[...,None]+C)).max(-1); d=cv2.GaussianBlur(d,(0,0),.7); a=ss(16,52,d)*s.near
        for y0,y1,x0,x1 in letters:          # a line that has to stay readable over anything: only its own light letters, no scenery
            q=slice(y0,y1),slice(x0,x1); z=x[q]; L=z.max(-1); sat=L-z.min(-1); base=(np.array([235.,235.,235.])*T[q][...,None]+C[q]).max(-1); a[q]=np.maximum(ss(12,70,L-np.minimum(base,150)),ss(34,80,sat)*ss(70,120,L))*(s.near[q])
        A=(1-T)*(1-a)+a; return A,C*(1-a[...,None])+x*a[...,None]
if __name__=='__main__':
    from sheet import rd
    nm,o=sys.argv[1:3]; Y=Lay(nm); O=[]
    for k in map(int,sys.argv[3:]):
        f=next(rd(k,k+1,1,1920,1080))[1]; d=f'projects/edit04/cl/{nm}/'; w=cv2.imread(d+(f'x_{k:05d}.png' if os.path.exists(d+f'x_{k:05d}.png') else f'w_{k:05d}.png')); A,P=Y.parts(f,w,[BOX[nm][q] for q in ('feed','cap') if q in BOX[nm]]); O.append(np.clip(P+128*(1-A[...,None]),0,255).astype(np.uint8))
    cv2.imwrite(o,np.vstack([cv2.resize(a,None,fx=.66,fy=.66,interpolation=cv2.INTER_AREA) for a in O]),[1,90])
