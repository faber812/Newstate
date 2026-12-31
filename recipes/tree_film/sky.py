"""Night sky seen towards +y: stars and faint northern lights over the wood -> tmp/sky.npy, coordinates u=x/y (-1.3..1.3), v=z/y (-.1..1.2)"""
import numpy as np,cv2
r=np.random.default_rng(7); W,H=3072,1536; u=np.linspace(-1.3,1.3,W)[None]; v=np.linspace(-.1,1.2,H)[:,None]
def n1(x,f,s): g=np.random.default_rng(s).random(4096); q=x*f+100; i=np.floor(q).astype(int); t=q-i; t=t*t*(3-2*t); return g[i%4096]*(1-t)+g[(i+1)%4096]*t
I=np.zeros((H,W,3),np.float32); base=np.exp(-np.clip(v,0,9)*2.6); I+=base[...,None]*np.array([.020,.036,.080])+np.array([.006,.011,.034])
for k,(h,amp,f,s,w) in enumerate(((.135,.05,2.1,3,1.),(.215,.06,1.5,9,.6))):
    v0=h+amp*(n1(u,f,s)-.5)*2+.03*(n1(u,f*4,s+1)-.5); d=v-v0; ray=.45+.55*n1(u+.10*n1(u,3,s+4),46,s+2)*(.5+.5*n1(u,9,s+3)); env=np.clip(1.25*n1(u,1.7,s+5)-.05,0,1)
    a=np.where(d<0,np.exp(d/.018),np.exp(-d/(.055+.12*ray)))*ray*env*w; c=np.clip(d/.30,0,1)[...,None]; I+=a[...,None]*((1-c)*np.array([.030,.30,.17])+c*np.array([.16,.07,.30]))*.62
for i in range(2300):
    x,y=int(r.integers(2,W-2)),int(r.integers(int(H*.10),H-2)); b=float(r.pareto(1.7)*.10+.05); c=np.array([1,.93,.85]) if r.random()<.3 else np.array([.82,.9,1.]); I[y,x]+=c*min(b,3)*1.4; 
    if b>.5: I[y-1:y+2,x-1:x+2]+=c*b*.25
np.save('projects/ny27/tmp/sky.npy',I.astype(np.float32)); cv2.imwrite('projects/ny27/tmp/sky.jpg',(np.clip(1-np.exp(-I[::-2,::2,::-1]*1.75),0,1)**(1/2.2)*255).astype(np.uint8))
