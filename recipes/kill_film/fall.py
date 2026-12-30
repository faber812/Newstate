"""Shared path of the fall (no Blender needed): the same numbers dive.py uses, read out of its source, plus the way down from the whole island. cam(k) -> x,y,alt,pitch,yaw for film frame k."""
import math,os,numpy as np
src=open('projects/film02/dive.py').read(); a=src.index("D='projects"); b=src.index("def ring(k)"); c=src.index("def pchip"); d=src.index("def mat(name"); code=src[a:c].replace('Matrix','object')+src[c:d]; ns={'math':math,'np':np,'os':os}; exec(code,ns); campath,carpos,ring,pchip,LAND,G0,ground=[ns[k] for k in ('campath','carpos','ring','pchip','LAND','G0','ground')]
W,H=1920,880; F=987.
def low(k):
    p,R=campath(k); f=-R[:,2]; return dict(x=p[0],y=p[1],alt=p[2],pitch=math.degrees(math.asin(max(-1,min(1,f[2])))),yaw=math.degrees(math.atan2(R[1,0]*-1,R[0,0])),R=R,p=p)
_e=low(96); _KT=np.array([-1,0,40,48,56,64,74,86,96],float); _c=carpos(96)
_K=dict(x=[285,290,330,620,1290,_c[0]-165,_c[0]-100,_c[0]-66,_e['x']],y=[170,168,150,-60,-600,_c[1]-250,_c[1]-170,_c[1]-104,_e['y']],a=[math.log(v) for v in (6300,6280,5700,4300,2380,1720,1540,1400,_e['alt'])],p=[-89.7,-89.7,-89.5,-88,-84.5,-81.5,-82.6,-84.8,_e['pitch']],w=[0,0,.5,5,15,23.5,28,32,_e['yaw']])
def cam(k):
    if k>=96: q=low(k); return q
    v={n:float(pchip(_KT,np.array(q,float),max(k,-.99))) for n,q in _K.items()}; return dict(x=v['x'],y=v['y'],alt=math.exp(v['a']),pitch=v['p'],yaw=v['w'])
def view(k):
    """for studio.world: square pixels, 1920x880, later stretched to 1080 like the recording"""
    q=cam(k); return dict(x=q['x'],y=q['y'],alt=q['alt'],pitch=q['pitch'],yaw=q['yaw'],fov=2*math.degrees(math.atan(960/F)))
def rays(k,w,h):
    """for a picture w x h (whole frame): camera place and directions of all pixels"""
    q=view(k); p,y=math.radians(q['pitch']),math.radians(q['yaw']); f=np.array([math.sin(y)*math.cos(p),math.cos(y)*math.cos(p),math.sin(p)]); r=np.array([math.cos(y),-math.sin(y),0]); u=np.cross(r,f); X=((np.arange(w)+.5)/w-.5)*1920/F; Y=-((np.arange(h)+.5)/h-.5)*880/F; return np.array([q['x'],q['y'],q['alt']]),f[None,None]+X[None,:,None]*r+Y[:,None,None]*u
def pix(k,P,w=1920,h=1080):
    """world points -> pixels"""
    q=view(k); p,y=math.radians(q['pitch']),math.radians(q['yaw']); f=np.array([math.sin(y)*math.cos(p),math.cos(y)*math.cos(p),math.sin(p)]); r=np.array([math.cos(y),-math.sin(y),0]); u=np.cross(r,f); v=np.atleast_2d(P)-[q['x'],q['y'],q['alt']]; z=v@f; return np.stack([w/2+v@r/z*F*w/1920,h/2-v@u/z*F*h/880],1)
