"""The kill caption cut out of the recorded picture: letters and badge only, with their own shadow, so that nothing of the old place stays behind it."""
import cv2,numpy as np
W,H=1920,1080
# boxes: (x0,y0,x1,y1,rule)   bright: pale letters, red: red ones, icon: whole badge;  band: the game's own dark strip
CAPS={'door':dict(L=[(694,682,1226,724,'bright')],band=(656,664,1262,738)),
 'bridge':dict(L=[(866,788,1054,826,'red'),(760,832,1162,868,'bright')],band=(740,782,1172,876)),
 'window':dict(L=[(668,745,874,786,'pink'),(874,745,1028,786,'pale'),(1028,745,1332,786,'pink'),(934,798,1068,840,'red'),(853,785,912,855,'icon')],band=None),
 'exit':dict(L=[(668,672,1248,714,'bright')],band=(656,650,1288,728))}
_c={}
def matte(n,rec):
    """(letters 0..1, darkening 0..1)"""
    if n in _c: return _c[n]
    A=np.zeros((H,W),np.float32)
    for x0,y0,x1,y1,r in CAPS[n]['L']:
        q=rec[y0:y1,x0:x1].astype(np.float32); b,g,d=q[...,0],q[...,1],q[...,2]
        if r=='bright': a=np.clip((np.minimum(g,d)-128)/62,0,1); k=np.minimum(g,d); th=k-cv2.morphologyEx(k,cv2.MORPH_OPEN,np.ones((11,11),np.uint8)); a=np.minimum(a,np.clip((th-22)/34,0,1))
        elif r=='red': a=np.clip((d-g-42)/40,0,1)
        elif r=='pink': k=d-g; th=k-cv2.morphologyEx(k,cv2.MORPH_OPEN,np.ones((11,11),np.uint8)); a=np.clip((th-16)/20,0,1)
        elif r=='pale': k=np.minimum(np.minimum(g,d),b); th=k-cv2.morphologyEx(k,cv2.MORPH_OPEN,np.ones((11,11),np.uint8)); a=np.clip((th-40)/45,0,1)
        else: a=cv2.GaussianBlur(np.pad(np.ones((y1-y0-8,x1-x0-8),np.float32),4),(0,0),2)
        A[y0:y1,x0:x1]=np.maximum(A[y0:y1,x0:x1],a)
    S=np.clip(cv2.GaussianBlur(A,(0,0),5)*2.6,0,1)*.75; b=CAPS[n]['band']
    if b: m=np.zeros((H,W),np.float32); m[b[1]:b[3],b[0]:b[2]]=.55; S=np.maximum(S*.6,cv2.GaussianBlur(m,(0,0),1))
    _c[n]=A,S; return A,S
if __name__=='__main__':
    import sys; sys.path[:0]=['projects/bad05','.']
    from foot import frame
    O=[]
    for n,k in (('door',2604),('bridge',3793),('window',4285),('exit',4775)):
        r=frame(k); A,S=matte(n,r); bg=np.full((H,W,3),np.float32([150,175,190])); bg[:,::40]=90; o=bg*(1-S[...,None]); o=o*(1-A[...,None])+r*A[...,None]; O.append(np.clip(o,0,255).astype(np.uint8)[640 if n!='window' else 720:900 if n!='exit' else 760,580:1360][:150])
    O=[cv2.copyMakeBorder(a,0,150-a.shape[0],0,0,cv2.BORDER_CONSTANT) for a in O]; cv2.imwrite('projects/bad05/tmp/capm.jpg',cv2.resize(np.vstack(O),None,fx=1.5,fy=1.5),[1,92])
