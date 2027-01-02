"""What my buttons on foot do to the picture: picture = scene*T + C, from how much every pixel moves over many scenes.  -> trk/hudfoot.npz (T, C, sd, m)
part i n -> sums;  join -> the maps"""
import sys,cv2,numpy as np; sys.path[:0]=['projects/bad05','.']
from sheet import rd
R=[(1500,1690,5),(1760,2016,5),(2120,2520,5),(2570,2630,5),(3760,3985,5),(4225,4335,5),(4356,4640,5),(4690,4778,5),(4784,4900,5),(5092,5250,5),(5290,5454,5)]
P='/home/user/Newstate/projects/bad05/trk/'
if sys.argv[1]=='part':
    i,n=int(sys.argv[2]),int(sys.argv[3]); N=0; m=np.zeros((1080,1920,3)); q=m.copy()
    for a,b,s in R[i::n]:
        for k,f in rd(a,b,s,1920,1080): g=f.astype(np.float64); m+=g; q+=g*g; N+=1
    np.savez(P+f'hf{i}.npz',m=m,q=q,N=N); print(i,N)
else:
    m=0;q=0;N=0
    for i in range(int(sys.argv[2])): z=np.load(P+f'hf{i}.npz'); m=m+z['m']; q=q+z['q']; N+=int(z['N'])
    m/=N; sd=np.sqrt(np.maximum(q/N-m*m,0)); print('frames',N); np.savez_compressed(P+'hudraw.npz',m=m.astype(np.float32),sd=sd.astype(np.float32)); o=np.vstack([np.clip(m,0,255),np.clip(sd*3,0,255)]).astype(np.uint8); cv2.imwrite('/home/user/Newstate/projects/bad05/tmp/hr.jpg',o[::1,::1],[1,90])
