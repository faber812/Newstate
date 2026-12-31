"""Letters of the last kill's caption, which lies over the small map: what is bright now and was not before it came up. Writes t/cap10.npy (full size, 0..1)."""
import sys; sys.path[:0]=['projects/ny27/at']
from base import *
Y0,Y1,X0,X1=800,890,600,1320; BEFORE=(4030,4052); WHILE=(4064,4110)
b=np.median(np.stack([a[Y0:Y1,X0:X1].min(-1).copy() for a in rd(*BEFORE)]),axis=0).astype(np.float32)
a=np.percentile(np.stack([a[Y0:Y1,X0:X1].min(-1).copy() for a in rd(*WHILE)]),30,axis=0).astype(np.float32)
g=np.minimum(b*.62,150); al=np.clip((a-g-26)/(172-g-26),0,1); al[:36]=0; al[65:]=0; al[:,:101]=0; al[:,621:]=0      # the game's plate darkens the ground to .62
n,lab,st,_=cv2.connectedComponentsWithStats(cv2.dilate((al>.25).astype(np.uint8),np.ones((3,1),np.uint8))); keep=np.zeros_like(al)
for i in range(1,n):
    if st[i][3]>=9 and st[i][4]>18: keep[lab==i]=1      # single bright houses of the map are smaller than a letter
M=np.zeros((H,W),np.float32); M[Y0:Y1,X0:X1]=np.clip(al*cv2.GaussianBlur(keep,(0,0),.5),0,1)
if __name__=='__main__': np.save('projects/ny27/at/t/cap10.npy',M); print('letters cover %d pixels'%(M>.5).sum())
