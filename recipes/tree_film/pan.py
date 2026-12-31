import sys,cv2,numpy as np; sys.path[:0]=['.']; from studio.video import frames
z=np.load('projects/ny27/tmp/hud.npz'); m=cv2.resize(z['fill'],(480,270),interpolation=cv2.INTER_NEAREST)>0; m[110:200,30:200]=1; m[160:270,155:260]=1; m[160:200,140:330]=1; m[:32,150:330]=1
for a in sys.argv[1:]:
    x,y=[int(v) for v in a.split(':')]; F=[cv2.cvtColor(f,cv2.COLOR_RGB2GRAY) for f in frames('projects/ny27/src.mp4',480,270,x/60-.004,y-x+1,fps=60)]; D=cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST); r=[]
    for i in range(len(F)-1): f=D.calc(F[i],F[i+1],None)[~m]; r.append(np.median(f,0)*4)
    r=np.array(r); print(a,'dx/dy px a frame (sum over 4 frames):',' '.join('%d:%d,%d'%(x+i,*r[i:i+4].sum(0)) for i in range(0,len(r),4)))
