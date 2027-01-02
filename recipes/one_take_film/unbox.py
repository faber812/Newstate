"""The dark see-through boxes of the interface (feed lines, kill captions) undone: what is under them is still in the recording, only darker.
box(f, (x0,y0,x1,y1)) -> f with the box taken off and its letters filled from the nearest clean pixels"""
import sys,cv2,numpy as np; sys.path[:0]=['projects/bad05','.']
def edges(f,b):
    """exact box near b: rows and columns where the picture steps down in brightness"""
    x0,y0,x1,y1=b; g=f.mean(-1); m=8; ys=[]
    for y,s in ((y0,1),(y1,-1)):
        r=range(max(3,y-m),min(1076,y+m+1)); d=[np.median((g[q-3:q].mean(0)-g[q+1:q+4].mean(0))[x0+20:x1-20])*s for q in r]; ys.append(list(r)[int(np.argmax(d))])
    return ys
def box(f,b,col=None,full=True):
    f=f.astype(np.float32); x0,y0,x1,y1=b; g=f.mean(-1); I=[];O=[]
    for y,s in ((y0,1),(y1,-1)):          # pairs just inside / just outside the long edges
        a=f[y+s*3:y+s*7:s,x0+6:x1-6].mean(0); o=f[y-s*7:y-s*3:s,x0+6:x1-6].mean(0); I.append(a); O.append(o)
    I=np.concatenate(I); O=np.concatenate(O); q=np.abs(np.gradient(cv2.GaussianBlur(O.mean(-1)[None],(0,0),3)[0]))<4; i,o=I[q].mean(-1),O[q].mean(-1); ok=np.ones(len(i),bool)
    for _ in range(8):
        A=np.stack([o[ok],np.ones(ok.sum())],1); k,c=np.linalg.lstsq(A,i[ok],rcond=None)[0]; r=i-(k*o+c); ok=np.abs(r)<max(3.,1.5*np.median(np.abs(r)))
    k=float(np.clip(k,.2,.98)); q=f[y0:y1,x0:x1]; u=(q-c)/k
    bg=cv2.medianBlur(np.clip(q,0,255).astype(np.uint8),31).astype(np.float32); d=(q-bg); let=((d.max(-1)>16)|((q.max(-1)-q.min(-1))>95)).astype(np.uint8); let=cv2.morphologyEx(let,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8)); let=cv2.dilate(let,np.ones((7,7),np.uint8))
    r=f.copy(); r[y0:y1,x0:x1]=np.clip(u,0,255); M=np.zeros(f.shape[:2],np.uint8); M[y0:y1,x0:x1]=let; e=np.zeros_like(M); cv2.rectangle(e,(x0,y0),(x1-1,y1-1),1,7); M|=e; return r,M,(k,float(c),int(ok.sum()),float(np.abs(i-(k*o+c))[ok].mean()))
if __name__=='__main__':
    from foot import frame
    P='/home/user/Newstate/projects/bad05/tmp/'; O=[]
    for n,k,B in (('window',4285,[(141,450,684,498),(141,530,684,578)]),('door',2604,[(141,450,690,498),(141,530,410,578),(656,666,1264,740)]),('exit',4775,[(141,450,470,498),(141,530,556,578),(141,610,576,658),(656,660,1288,728)]),('bridge',3793,[(141,450,690,498)])):
        f=frame(k); r=f.copy(); M=np.zeros(f.shape[:2],np.uint8)
        for b in B:
            b=list(b); b[1],b[3]=edges(f,b); r,m,i=box(r,b); M|=m; print(n,b,[round(v,3) for v in i])
        from pm import smooth
        z=cv2.inpaint(np.clip(r,0,255).astype(np.uint8),M,3,cv2.INPAINT_TELEA); q=slice(430,760),slice(60,1320); O.append(np.hstack([f[q].astype(np.uint8),z[q]]))
    cv2.imwrite(P+'unbox.jpg',np.vstack(O),[1,90])
