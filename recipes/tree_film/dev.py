"""Develops tree frames as they appear: every finished .exr -> denoised layers, packed .zl; the .exr goes. python dev.py dir threads [stop file]"""
import sys,os,glob,time,pickle,numpy as np,zstandard as Z; sys.path.insert(0,'projects/ny27')
def pack(O):
    c=Z.ZstdCompressor(level=3); R={}
    for k,v in O.items(): a=np.ascontiguousarray(v,np.float16).view(np.uint16); a=(a&0xFFF8) if k in('amb','gA','gB','gC','gD','ref') else a&0xFFFC; b=a.reshape(-1).view(np.uint8).reshape(-1,2).T.copy(); R[k]=(v.shape,c.compress(b.tobytes()))
    return R
def load(p):
    d=Z.ZstdDecompressor(); O={}
    for k,(s,b) in pickle.load(open(p,'rb')).items(): a=np.frombuffer(d.decompress(b),np.uint8).reshape(2,-1).T.copy().reshape(-1).view(np.uint16); O[k]=a.view(np.float16).reshape(s)
    return O
if __name__=='__main__':
    from oidn import Den,develop
    d=Den(int(sys.argv[2])); stop=sys.argv[3] if len(sys.argv)>3 else None
    while True:
        F=sorted(glob.glob(sys.argv[1]+'/*/*.exr'),key=os.path.getmtime); n=0
        for p in F:
            if time.time()-os.path.getmtime(p)<4 : continue
            t=time.time()
            try: O,_=develop(p,d)
            except Exception as e: print('bad',p[-14:],repr(e)[:80],flush=True); os.rename(p,p+'.bad'); continue
            O={k:np.nan_to_num(v) for k,v in O.items()}; pickle.dump(pack(O),open(p+'.t','wb')); os.replace(p+'.t',p[:-4]+'.zl'); os.remove(p); n+=1; print(p[-14:],'%.1fs'%(time.time()-t),'%.0f MB'%(os.path.getsize(p[:-4]+'.zl')/1e6),flush=True)
        if stop and os.path.exists(stop) and not glob.glob(sys.argv[1]+'/*/*.exr'): break
        if not n: time.sleep(2)
