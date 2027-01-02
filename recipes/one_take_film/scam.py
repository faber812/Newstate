"""Camera of my recording for frames 160-241 in the field of the first drive: cam(k) -> C, R, f (film pixels across), fy"""
import sys,json,numpy as np; sys.path[:0]=['projects/bad05','.']
from duel import Duel
W=Duel('p0'); RY=1080/884; _i={int(k):v for k,v in json.load(open('/home/user/Newstate/projects/bad05/trk/p0/incar.json')).items()}
def cam(k):
    if k<=230.5: C,R,f=W.cam('a',min(k,230)); return C,R,1004.
    a=int(np.clip(np.floor(k),231,240)); q=_i[a]; return np.array(q['C']),np.array(q['R']),q['f']
def proj(X,k): C,R,f=cam(k); q=(np.atleast_2d(X)-C)@R.T; return np.stack([960+f*q[:,0]/q[:,2],540+f*RY*q[:,1]/q[:,2],q[:,2]],1)
if __name__=='__main__':
    for xc,y,w,turn,cap in ((-1.25,4.2,4.6,0,.95),(-1.0,4.2,4.6,-10,.95),(-.9,4.2,5.0,-15,1.),(-.6,4.4,5.2,-12,1.05),(-.9,3.8,4.6,-15,.95)):
        a=np.radians(turn); E=[np.array([xc+s*w/2*np.cos(a),y+s*w/2*np.sin(a),z]) for s in (-1,1) for z in (-.33,-.33+cap)]; print('centre',xc,y,'width',w,'turn',turn,'cap',cap)
        for k in (168,180,192,204,216,222,226,230,231,232,233,234,235): p=proj(np.array(E),k); print('   ',k,'left %.2f  right %.2f   left letter %d..%d   right letter %d..%d'%(p[0,0]/1920,p[2,0]/1920,p[1,1],p[0,1],p[3,1],p[2,1]))
