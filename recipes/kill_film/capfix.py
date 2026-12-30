"""The caption of kill 7 comes up while the recording's own join already turns and zooms the picture (source 2072-2079). Its letters are put back to their place, averaged and laid on
a calm dark plate. Needs the straightened windows lab/t/cap7_*.npy -> tmp/cap/c7.npz (x0,y0, letters 0..1, plate 0..1)."""
import sys,cv2,numpy as np; sys.path[:0]=['projects/film02','.']
S='projects/film02/lab/t/'; X0,Y0=640,640
def letters(w): g=w.mean(-1); g=g-cv2.GaussianBlur(g,(0,0),6); return g/(14+cv2.GaussianBlur(np.abs(g),(0,0),16))
b=(slice(26,110),slice(80,575)); ref=letters(np.load(S+'cap7_2077.npy'))[b].astype(np.float32); L=[]; core=ref[14:66,28:472]
for n in (2074,2075,2076,2077,2078,2079):
    q=letters(np.load(S+f'cap7_{n}.npy')).astype(np.float32); best=(-1,)
    for sx in np.linspace(.965,1.035,29):
        for sy in (.96,.98,1.,1.02,1.04):
            M=np.float32([[sx,0,(1-sx)*325],[0,sy,(1-sy)*68]]); w=cv2.warpAffine(q,M,(q.shape[1],q.shape[0]),flags=cv2.INTER_CUBIC); r=cv2.matchTemplate(w[b[0].start+14-14:b[0].start+66+14,b[1].start+28-20:b[1].start+472+20],core,cv2.TM_CCOEFF_NORMED); _,c,_,(dx,dy)=cv2.minMaxLoc(r)
            if c>best[0]: best=(c,w,dx-20,dy-14,sx,sy)
    c,w,dx,dy,sx,sy=best; L.append(w[b[0].start+dy:b[0].stop+dy,b[1].start+dx:b[1].stop+dx]); print(n,'corr %.2f'%c,dx,dy,'%.3f %.2f'%(sx,sy))
A=np.sort(np.stack(L),0)[-4:].mean(0); a=np.clip((A-.22)/1.0,0,1); r=np.where(a[14:66].max(1)>.6)[0]+14; c=np.where(a[14:66,30:450].max(0)>.75)[0]+30; r=r[r>=29]; print('lines',r[0],r[-1],'columns',c[0],c[-1]); a[:r[0]-2]=0; a[r[-1]+3:]=0; a[:,:c[0]-3]=0; a[:,c[-1]+4:]=0; np.savez_compressed('projects/film02/tmp/cap/c7.npz',a=a.astype(np.float32),x0=X0+b[1].start,y0=Y0+b[0].start)
