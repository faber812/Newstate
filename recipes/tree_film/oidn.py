"""Open Image Denoise from the library that comes with Blender; reading of the rendered layers. python oidn.py dir [threads]: every .exr -> .npz, the .exr goes"""
import ctypes as C,numpy as np,glob,sys,os
B=os.environ.get('BPYLIB','projects/ny27/lab/bvenv/lib/python3.13/site-packages/bpy/lib/')
class Den:
    def __init__(s,th=2):
        C.CDLL(B+'libOpenImageDenoise_core.so.2.5.0',mode=C.RTLD_GLOBAL); L=s.L=C.CDLL(B+'libOpenImageDenoise.so.2'); V=C.c_void_p
        L.oidnNewDevice.restype=V; L.oidnNewDevice.argtypes=[C.c_int]; L.oidnNewFilter.restype=V; L.oidnNewFilter.argtypes=[V,C.c_char_p]; L.oidnSetDeviceInt.argtypes=[V,C.c_char_p,C.c_int]; L.oidnCommitDevice.argtypes=[V]
        L.oidnSetSharedFilterImage.argtypes=[V,C.c_char_p,V,C.c_int]+[C.c_size_t]*5; L.oidnSetFilterBool.argtypes=[V,C.c_char_p,C.c_bool]; L.oidnCommitFilter.argtypes=[V]; L.oidnExecuteFilter.argtypes=[V]; L.oidnReleaseFilter.argtypes=[V]; L.oidnGetDeviceError.argtypes=[V,C.POINTER(C.c_char_p)]; L.oidnGetDeviceError.restype=C.c_int
        s.d=L.oidnNewDevice(1); L.oidnSetDeviceInt(s.d,b'numThreads',th); L.oidnCommitDevice(s.d)
    def __call__(s,c,al,no):
        L=s.L; A=[np.ascontiguousarray(a,np.float32) for a in (c,al,no)]; o=np.zeros_like(A[0]); h,w=o.shape[:2]; f=L.oidnNewFilter(s.d,b'RT')
        for n,a in zip((b'color',b'albedo',b'normal',b'output'),A+[o]): L.oidnSetSharedFilterImage(f,n,a.ctypes.data,3,w,h,0,12,w*12)
        L.oidnSetFilterBool(f,b'hdr',True); L.oidnCommitFilter(f); L.oidnExecuteFilter(f); e=C.c_char_p(); k=L.oidnGetDeviceError(s.d,C.byref(e)); L.oidnReleaseFilter(f)
        if k: print('oidn',k,e.value)
        return o
def read(p):
    import OpenEXR
    with OpenEXR.File(p) as f:
        ch={}
        for part in f.parts: ch.update({k:v.pixels for k,v in part.channels.items()})
    def get(n):
        for k in ch:
            if k.split('.')[-1]==n or k==n or k.endswith('.'+n): return ch[k]
            if k.rsplit('.',1)[0].endswith(n) : return ch[k]
        return None
    return ch
def layer(ch,name,ax='RGB'):
    q=[]
    for a in ax:
        k=[k for k in ch if k.endswith(f'{name}.{a}')]; q.append(ch[k[0]] if k else None)
    if q[0] is None:
        k=[k for k in ch if k.endswith(name) or k.rsplit('.',1)[0].endswith(name)]; a=ch[k[0]]; return np.asarray(a,np.float32)
    return np.stack([np.asarray(a,np.float32) for a in q],-1)
def develop(p,den):
    ch=read(p); al=layer(ch,'Denoising Albedo'); no=layer(ch,'Denoising Normal','XYZ'); R={g:layer(ch,'ViewLayer.'+g)[...,:3] for g in ('amb','gA','gB','gC','gD')}; R['ref']=np.maximum(layer(ch,'ViewLayer.Combined')[...,:3]-sum(R.values()),0); O={g:np.maximum(den(v,al,no),0).astype(np.float16) for g,v in R.items()}
    O['nor']=layer(ch,'ViewLayer.nor')[...,:3].astype(np.float16); O['cov']=layer(ch,'cov','X').squeeze().astype(np.float16); O['bid']=layer(ch,'bid','X').squeeze().astype(np.float16); return O,ch
if __name__=='__main__':
    d=Den(int(sys.argv[2]) if len(sys.argv)>2 else 2)
    for p in sorted(glob.glob(sys.argv[1]+'/*.exr')):
        O,_=develop(p,d); np.savez(p[:-4]+'.tmp.npz',**O); os.replace(p[:-4]+'.tmp.npz',p[:-4]+'.npz'); os.remove(p)
