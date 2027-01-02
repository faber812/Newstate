"""Masks of both cars in his frames.  segb.py a b step  -> trk/p2/m/b_01193.npz  (my=my car, his=his car; film size halves)"""
import sys,os,cv2,numpy as np; sys.path[:0]=['projects/bad05','projects/film02','.']
from seg import film,sam
def dec(e,pts): m,s=sam.decode(e,None,pts,(1080,1920)); b=int(np.argmax(s)); q=cv2.resize(m[b].astype(np.float32),(960,540),interpolation=cv2.INTER_CUBIC); return 1/(1+np.exp(-np.clip(q*1.5,-20,20))),s[b]
# boxes by hand every few frames: my car, his car (film points)
MY={1181:(1350,340,1780,790),1182:(1270,330,1710,760),1183:(1190,325,1630,720),1184:(1110,315,1550,690),1185:(1030,310,1450,660),1186:(950,305,1340,650),1187:(880,310,1340,640),1188:(880,315,1370,640),1190:(840,320,1420,640),1193:(840,320,1420,660),1200:(810,320,1420,690),1207:(770,330,1440,730),1214:(740,360,1450,800),1221:(780,380,1560,930),1228:(900,400,1620,1020),1235:(560,410,1360,760),1242:(820,410,1400,760)}
HIS={1184:(500,560,1340,1080),1187:(560,570,1340,1080),1193:(560,580,1330,1080),1200:(560,580,1330,1080),1214:(540,590,1350,1080),1228:(520,590,1360,1080),1242:(480,560,1360,1080)}
def box(T,k): K=sorted(T); return tuple(np.interp(k,K,[T[q][i] for q in K]) for i in range(4))
if __name__=='__main__':
    os.makedirs('projects/bad05/trk/p2/m',exist_ok=True); a,b,st=map(int,sys.argv[1:4])
    for k in range(a,b,st):
        f=film('b',k); e=sam.embed(f[...,::-1],1); h=box(HIS,k); m=box(MY,k); H,sh=dec(e,[(h[0],h[1],2),(h[2],h[3],3),((h[0]+h[2])/2,h[1]+200,1)]); M,sm=dec(e,[(m[0],m[1],2),(m[2],m[3],3),((m[0]+m[2])/2,m[1]+110,1),((h[0]+h[2])/2,h[1]+230,0)]); np.savez_compressed(f'projects/bad05/trk/p2/m/b_{k:05d}.npz',my=(M*255).astype(np.uint8),his=(H*255).astype(np.uint8)); print(k,'my %.2f his %.2f'%(sm,sh),end=' ',flush=True)
        v=cv2.resize(f,(960,540)).astype(np.float32); v=v*(1-.5*M[...,None]-.5*H[...,None]*(1-M[...,None]))+M[...,None]*.5*np.array([255,0,255])+H[...,None]*(1-M[...,None])*.5*np.array([0,255,0]); v=np.clip(v,0,255).astype(np.uint8); cv2.putText(v,str(k),(8,30),0,1,(0,255,255),2); cv2.imwrite(f'projects/bad05/trk/p2/m/v_{k:05d}.jpg',np.clip(v,0,255).astype(np.uint8))
