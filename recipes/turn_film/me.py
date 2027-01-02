"""Cut-out of the player for every cleaned frame.  python me.py A|B a b step  -> cl/<A|B>/p_fffff.png"""
import sys,os,cv2,numpy as np; sys.path[:0]=['projects/film02','projects/edit04','.']
import sam
from sheet import rd
from wash import setup,unblend
def hat(f,last=None):
    h=cv2.cvtColor(f,cv2.COLOR_BGR2HSV); r=(((h[...,0]<5)|(h[...,0]>174))&(h[...,1]>165)&(h[...,2]>120)).astype(np.uint8); r[:430]=0; r[770:]=0; r[:,:560]=0; r[:,1100:]=0; r=cv2.morphologyEx(r,cv2.MORPH_OPEN,np.ones((9,9),np.uint8)); n,l,st,c=cv2.connectedComponentsWithStats(r)
    if n<2: return last
    i=1+int(np.argmax(st[1:,4])); return (c[i][0],c[i][1]) if st[i,4]>900 else last
if __name__=='__main__':
    nm=sys.argv[1]; S=setup(nm); last=None
    for r in sys.argv[2:]:
        a,b,s=map(int,r.split(':'))
        for n,f in rd(a,b,s,1920,1080):
            d=f'projects/edit04/cl/{nm}/'; 
            if os.path.exists(d+f'u_{n:05d}.png'): u=cv2.imread(d+f'u_{n:05d}.png')
            else: u,bad=unblend(nm,n,f,S); cv2.imwrite(d+f'u_{n:05d}.png',u,[cv2.IMWRITE_PNG_COMPRESSION,1]); cv2.imwrite(d+f'b_{n:05d}.png',bad)
            last=hat(f,last)
            if nm=='B' and n<2626: last=(893,668)
            if last is None: last=(885,640)
            x,y=last; e=sam.embed(u[...,::-1],1); m,q=sam.decode(e,None,[(700,560,2),(1075,1079,3),(880,700,1),(850,800,1),(800,1020,1),(930,1030,1)] if nm=='B' and n<2626 else [(x-300,y-75,2),(min(x+150,1100),1079,3),(x,y,1),(x-60,y+185,1),(x+15,y+270,1),(x-20,y+360,1)],(1080,1920)); i=0 if q[0]>=q[2]-.02 else 2; M=(cv2.resize(m[i],(1920,1080),interpolation=cv2.INTER_LINEAR)>0).astype(np.uint8)
            k,l,st,_=cv2.connectedComponentsWithStats(M); j=l[int(min(y+220,1070)),int(x-20)] if not(nm=='B' and n<2626) else l[800,850]; M=(l==(j if j else 1+int(np.argmax(st[1:,4])))).astype(np.uint8); M=cv2.morphologyEx(M,cv2.MORPH_CLOSE,np.ones((9,9),np.uint8)); cv2.imwrite(d+f'p_{n:05d}.png',M*255); print(n,'hat %d,%d'%(x,y),'area %.3f'%M.mean(),flush=True)
