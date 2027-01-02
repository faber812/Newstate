"""The field behind the closing words, without buttons and banner.  rec part/n -> end/s/k.png (recorded 86-168);  mid part/n -> end/m/F.png (film frames, pictures in between by RIFE)"""
import sys,os,cv2,numpy as np; sys.path[:0]=['projects/bad05','.']
from endmap import A,FA,FE
D='/home/user/Newstate/projects/bad05/end/'
if __name__=='__main__':
    p,n=(int(v) for v in sys.argv[2].split('/'))
    if sys.argv[1]=='rec':
        from drv import unblend,OP; from foot import frame; from pm import smooth; import banner,ban4
        K=list(range(86,169))[p::n]
        if [k for k in K if k<154]: ban4.run([k for k in K if k<154])
        for k in K:
            f=cv2.imread(D+f'n/{k}.png').astype(np.float32) if k<154 else banner.clean(k,frame(k)); s=unblend(f); op=(OP>.5).astype(np.uint8); q=smooth(cv2.resize(s,(960,540),interpolation=cv2.INTER_AREA).astype(np.float32),(cv2.resize(op*255,(960,540),interpolation=cv2.INTER_AREA)>0).astype(np.uint8)); q=cv2.resize(q,(1920,1080),interpolation=cv2.INTER_CUBIC); e=cv2.GaussianBlur(cv2.dilate(op,np.ones((3,3),np.uint8)).astype(np.float32),(0,0),1)[...,None]; cv2.imwrite(D+f's/{k}.png',np.clip(s*(1-e)+q*e,0,255).astype(np.uint8))
        print('RECDONE',p,flush=True)
    else:
        from rife import between
        for F in range(FA+p,FE,n):
            o=D+f'm/{F}.png'
            if os.path.exists(o): continue
            a=A(F); i=int(np.floor(a+1e-6)); u=a-i; r=lambda k:cv2.imread(D+f's/{k}.png'); cv2.imwrite(o,r(i) if u<.02 else r(i+1) if u>.98 else between(r(i),r(i+1),u)); print(F,'%.2f'%a,flush=True)
        print('MIDDONE',p,flush=True)
