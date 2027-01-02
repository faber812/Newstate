"""The frames before the film's first one (recorded 158-167): room for the words the chorus opens with.  pre.py -> pre/k.jpg"""
import sys,cv2,numpy as np; sys.path[:0]=['projects/bad05','.']
import sign6,scam,cam1; from sheet import rd
# scam.py knows the frames from 160 on, cam1.py all of them but a few pixels aside: cam1 moved onto scam
Q=range(162,167); dC=np.mean([np.array(scam.cam(k)[0])-np.array(cam1.cam(k)[0]) for k in Q],0); U,_,V=np.linalg.svd(sum(np.array(scam.cam(k)[1])@np.array(cam1.cam(k)[1]).T for k in Q)); dR=U@V
def cam(k):
    if k>=162: return scam.cam(k)
    C,R,f=cam1.cam(k); return np.array(C)+dC,dR@np.array(R),f
sign6.cam=cam
if __name__=='__main__':
    X=np.array([[-1.25+s*4.75/2,4.2,z] for s in (-1,1) for z in (-.345,.675)])
    for k in range(157,169): C,R,f=cam(k); q=(X-C)@np.array(R).T; print(k,'left %.1f right %.1f foot %.1f'%(960+f*q[0,0]/q[0,2],960+f*q[2,0]/q[2,2],540+f*cam1.RY*q[0,1]/q[0,2]),end=' ; ')
    print()
    for k,f in rd(158,169,1,1920,1080): o=sign6.picture(k,f.copy()); cv2.imwrite('/home/user/Newstate/projects/bad05/pre/%d.jpg'%k,np.clip(o,0,255).astype(np.uint8),[1,97,cv2.IMWRITE_JPEG_SAMPLING_FACTOR,0x111111])
