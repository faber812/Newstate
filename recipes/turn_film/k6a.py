"""Sixth kill, first step: every frame without the see-through interface, cut-outs of the enemy and of the gun.  python k6a.py part parts a b"""
import sys,os,cv2,numpy as np; sys.path[:0]=['projects/edit04','projects/film02','.']
from wash import setup,unblend,E3
from sheet import rd
from sam import embed,decode
# enemy: frame -> top (x,y), bottom (x,y)
EN={2724:(950,490,955,640),2726:(945,475,950,640),2729:(962,515,980,610),2734:(982,582,980,625),2739:(960,560,962,625),2744:(873,440,882,610),2749:(850,412,860,575),2754:(885,412,890,572),2759:(928,425,930,567),2764:(960,470,970,587),2769:(965,518,978,602),2774:(960,535,972,602),2779:(965,530,975,597),2784:(970,520,985,580),2789:(970,505,988,582),2794:(963,500,968,582),2799:(955,500,960,582),2804:(960,488,955,575),2809:(968,500,950,575),2814:(965,490,958,560)}
ks=sorted(EN)
def en(n): return [float(np.interp(n,ks,[EN[k][i] for k in ks])) for i in range(4)]
def cut(e,pts): m,s=decode(e,None,pts,(1080,1920)); i=int(np.argmax(s)); return cv2.resize(m[i],(1920,1080),interpolation=cv2.INTER_LINEAR),float(s.ravel()[i])
if __name__=='__main__':
    i,n,a,b=map(int,sys.argv[1:5]); K=list(range(a,b)); K=K[len(K)*i//n:len(K)*(i+1)//n]; S=setup('B'); D='projects/edit04/cl/K6/'
    for k,f in rd(K[0],K[-1]+1,1,1920,1080):
        u,bad=unblend('B',k,f,S); mv=(bad==255); cv2.imwrite(D+f'u_{k:05d}.png',u,[cv2.IMWRITE_PNG_COMPRESSION,1]); r={}
        e=embed(f[...,::-1].copy(),1)
        g,sg=cut(e,[(1030,660,1),(1050,860,1),(1150,720,1),(1000,1050,1),(1215,930,1)]); r['gun']=(np.clip(g,-4,4)*30+127).astype(np.uint8)
        if 2724<=k<=2814:
            x0,y0,x1,y1=en(k); q=[(min(x0,x1)-46,y0-30,2),(max(x0,x1)+46,y1+14,3),(x0,y0+6,1),((x0+x1)/2,(y0+y1)/2,1)]; m,s=cut(e,q); box=np.zeros((1080,1920),np.uint8); box[int(y0-44):int(y1+30),int(min(x0,x1)-64):int(max(x0,x1)+64)]=1; r['en']=(np.clip(m,-4,4)*30+127).astype(np.uint8)*box; print(k,'%.2f %.2f'%(sg,s),int((r['en']>127).sum()),end='  ',flush=True)
        np.savez_compressed(D+f'm_{k:05d}.npz',bad=bad,**r)
