"""his window cut to the film's shape.  crop.py out.jpg cols x0,y0,w frame frame ...   (x0,y0,w in the 1080x942 window; squeeze 1.222 like the recording or 5th number)"""
import sys,os,cv2,numpy as np; sys.path[:0]=['projects/bad05','.']
from hisview import his
def crop(g,x0,y0,w,sq=1.222,W=1920,H=1080):
    k=W/w; h=H/(k*sq); q=g.shape[1]/1080; M=np.float32([[k/q,0,-x0*k],[0,k*sq/q,-y0*k*sq]]); return cv2.warpAffine(g,M,(W,H),flags=cv2.INTER_CUBIC,borderValue=(160,0,160))
def pic(k):
    p=f'projects/bad05/sr/{k:05d}.png'
    if os.path.exists(p): return cv2.imread(p)
    for _,g in his(k,k+1): return g
if __name__=='__main__':
    o,cols=sys.argv[1],int(sys.argv[2]); a=[float(v) for v in sys.argv[3].split(',')]; O=[]
    for k in map(int,sys.argv[4:]): v=cv2.resize(crop(pic(k),*a),(960,540),interpolation=cv2.INTER_AREA); cv2.putText(v,str(k),(10,34),0,1,(0,255,255),2); O.append(v)
    while len(O)%cols: O.append(O[0]*0)
    cv2.imwrite(o,np.vstack([np.hstack(O[i:i+cols]) for i in range(0,len(O),cols)]),[1,88])
