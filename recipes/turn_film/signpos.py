"""Where the letters stand: on the real ground of the hill.  -> cl/sign.json : font size, place, height of every letter; cl/land.npz: the ground as a grid for Blender"""
import sys,json,cv2,numpy as np; sys.path[:0]=['projects/edit04','.']
from scipy.interpolate import LinearNDInterpolator
from endcam import End
E=End(); X=[l for l in E.L if l[0]=='land'][0][1]; h,w=X.shape[:2]; print('land',X.shape)
Q=X[::2,::2].reshape(-1,3); m=(Q[:,0]>-40)&(Q[:,0]<32)&(Q[:,1]>8)&(Q[:,1]<60); G=LinearNDInterpolator(Q[m,:2],Q[m,2])
if __name__=='__main__':
    xs=np.arange(-20,16,3.); ys=np.arange(12,48,2.); print('      '+' '.join('%6.0f'%x for x in xs))
    for y in ys: print('y %4.0f'%y+' '.join('%6.2f'%v for v in G(xs,np.full(len(xs),y))))
    np.savez('projects/edit04/cl/land.npz',X=X.astype(np.float32))
    from fontTools.ttLib import TTFont
    def row(text,font,width,cx,zc,y0,y1,track,arch=0.):
        """letters over the given width (metres) along the contour line of the hill at height zc; track = gap as a share of the cap height"""
        t=TTFont(f'projects/edit04/cl/archivo_{font}.ttf'); cm=t.getBestCmap(); hm=t['hmtx']; ch=t['OS/2'].sCapHeight; g=t['glyf']; box=[(g[cm[ord(c)]].xMin,g[cm[ord(c)]].xMax) if c!=' ' else (0,170) for c in text]; w=np.float32([b-a for a,b in box])/ch; tot=w.sum()+track*(len(text)-1); cap=width/tot; x=cx-width/2; xx=np.arange(-23,14,.25); ys=np.arange(y0,y1,.1); con=[]
        for q in xx:
            z=G(np.full(len(ys),q),ys); z=np.where(np.isfinite(z),z,-9); j=np.where(z>=zc-arch*((q-cx)/13)**2)[0]; con.append(ys[j[0]] if len(j) else y1)
        k=np.polyfit(xx[(xx>cx-width/2-1)&(xx<cx+width/2+1)],np.array(con)[(xx>cx-width/2-1)&(xx<cx+width/2+1)],2); O=[]
        for c,a in zip(text,w):
            xm=x+a*cap/2
            if c!=' ': y=float(np.polyval(k,xm)); gz=[float(G(xm+d*a*cap,y)) for d in (-.45,0,.45)]; O.append(dict(c=c,x=float(xm),y=y,z=float(zc-arch*((xm-cx)/13)**2),cap=float(cap),w=float(a*cap),font=font,turn=float(np.arctan(np.polyval(np.polyder(k),xm))*.45),low=min(gz),ground=gz))
            x+=(a+track)*cap
        return O
    R=dict(thanks=row('THANKS FOR','black',26.,-6.7,3.35,31,42.,.11),watch=row('WATCHING','black',26.,-6.7,-.1,30,40.,.10),nick=row(__import__('os').environ['NICK'],'black',27.,-6.7,1.2,30.5,42.,.09),follow=row('FOLLOW FOR MORE','black',27.,-6.7,-1.5,28.6,29.2,.13)); json.dump(R,open('projects/edit04/cl/sign.json','w'),indent=0)
    for n,r in R.items(): print(n,'cap %.2f'%r[0]['cap'],[(q['c'],round(q['x'],1),round(q['y'],1),round(q['low']-q['z'],1)) for q in r])
