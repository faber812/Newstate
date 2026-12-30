"""Things for the white world's shots: figure(bpy, pose) -> a soldier aiming a rifle (static mesh), bullet(bpy) -> golden bullet along +y, base at the origin, 1 long."""
import math,os,numpy as np
from mathutils import Vector,Matrix,Euler
G='projects/film02/lab/models3d/'
def _mesh(bpy,name,V,F,m=None,smooth=False):
    me=bpy.data.meshes.new(name); me.from_pydata([tuple(map(float,v)) for v in V],[],[tuple(int(i) for i in f) for f in F]); me.update(); o=bpy.data.objects.new(name,me); bpy.context.scene.collection.objects.link(o)
    if m: me.materials.append(m)
    if smooth: me.polygons.foreach_set('use_smooth',[True]*len(me.polygons))
    return o
def rifle():
    """rifle along +y, grip at the origin"""
    V=[];F=[]
    def box(x0,x1,y0,y1,z0,z1,dz=0):
        n=len(V); V.extend([(x0,y0,z0),(x1,y0,z0),(x1,y1,z0+dz),(x0,y1,z0+dz),(x0,y0,z1),(x1,y0,z1),(x1,y1,z1+dz),(x0,y1,z1+dz)]); F.extend([(n+3,n+2,n+1,n),(n+4,n+5,n+6,n+7),(n,n+1,n+5,n+4),(n+1,n+2,n+6,n+5),(n+2,n+3,n+7,n+6),(n+3,n,n+4,n+7)])
    box(-.022,.022,-.36,-.12,.00,.10,.02); box(-.028,.028,-.12,.22,.02,.13); box(-.018,.018,-.05,.0,-.10,.03); box(-.016,.016,.07,.13,-.16,.03); box(-.024,.024,.22,.52,.035,.115); box(-.010,.010,.52,.86,.062,.084); box(-.016,.016,.84,.93,.056,.090); box(-.024,.024,-.02,.20,.150,.200); box(-.012,.012,.02,.05,.125,.155); box(-.012,.012,.13,.16,.125,.155)
    return np.array(V),F
def _turn(a,b):
    """rotation that takes direction a to b"""
    a=a/np.linalg.norm(a); b=b/np.linalg.norm(b); v=np.cross(a,b); c=a@b; K=np.array([[0,-v[2],v[1]],[v[2],0,-v[0]],[-v[1],v[0],0]]); return np.eye(3)+K+K@K/(1+c+1e-9)
def _ax(ax,deg): a=np.radians(deg); x,y,z=np.array(ax,float)/np.linalg.norm(ax); K=np.array([[0,-z,y],[z,0,-x],[-y,x,0]]); return np.eye(3)+np.sin(a)*K+(1-np.cos(a))*K@K
def _ik(S,E,W,T,pole):
    """two bones: rest shoulder, elbow, wrist; new shoulder is S; wrist goes to T, elbow bends towards pole"""
    a,b=np.linalg.norm(E-S),np.linalg.norm(W-E); d=T-S; L=min(np.linalg.norm(d),(a+b)*.995); d=d/np.linalg.norm(d); x=(a*a-b*b+L*L)/(2*L); h=np.sqrt(max(a*a-x*x,0)); p=pole-d*(pole@d); p/=np.linalg.norm(p); return S+d*x+p*h,S+d*L
def posed(low=.20,lean=10.,side=28.,feet=((-.13,.30),(.17,-.26)),head=0.,grip=(.10,.24,1.36),aim=0.,tilt=0.,knee=0.):
    """the soldier in the stance of a shooter that looks along +y; returns vertices and the rifle's place (position, rotation)"""
    z=np.load('projects/film02/tmp/bul/soldier.npz'); V,W,J,par=z['V'],z['W'],z['J'],z['par']; N=[n.split(':')[-1] for n in z['names']]; ix={n:i for i,n in enumerate(N)}; R=[None]*len(N); H=J.copy(); X=lambda n:J[ix[n]]
    want={}
    def go(n):                                                        # joints from the root on; `want` holds world turns
        i=ix[n]; p=par[i]; Rp=np.eye(3) if p<0 else R[p]; R[i]=want.get(n,Rp); H[i]=(J[i]+[0,0,-low]) if p<0 else H[p]+Rp@(J[i]-J[p])
        for c in range(len(N)):
            if par[c]==i: go(N[c])
    base=_ax((0,0,1),-side); want['Hips']=_ax((0,0,1),-side*.6); [want.__setitem__(n,base@_ax((1,0,0),-lean*k)) for n,k in (('Spine',.35),('Spine1',.7),('Spine2',1.))]; want['Neck']=_ax((0,0,1),-side*.4)@_ax((1,0,0),-lean*.5); want['Head']=_ax((0,1,0),head)@_ax((1,0,0),-6); go('Hips')
    Ra=_ax((1,0,0),aim)@_ax((0,0,1),0); g=np.array(grip)-[0,0,low]
    for s,t,pole in (('Right',g+Ra@[0,-.02,-.03],np.array([.75,-.2,-.6])),('Left',g+Ra@[0,.34,.02],np.array([-.35,.0,-1.]))):
        S,E,Wr=X(s+'Arm'),X(s+'ForeArm'),X(s+'Hand'); go('Hips'); S1=H[ix[s+'Arm']]; e,w=_ik(S1,E-S+S1,Wr-S+S1,t-Ra@[0,.05,0],pole); want[s+'Arm']=_turn(E-S,e-S1); want[s+'ForeArm']=_turn(Wr-E,w-e); h=X(s+'HandMiddle1')-Wr; want[s+'Hand']=_turn(h,Ra@np.array([-.35 if s=='Right' else .5,.8,-.1 if s=='Right' else .25]))
    for s,(fx,fy) in (('Left',feet[0]),('Right',feet[1])):
        S,E,Wr=X(s+'UpLeg'),X(s+'Leg'),X(s+'Foot'); S1=H[ix[s+'UpLeg']]; up=.0 if s=='Left' or not knee else 0.; T=np.array([fx,fy,Wr[2]+up]); e,w=_ik(S1,E-S+S1,Wr-S+S1,T,np.array([-.12 if s=='Left' else .25,1.,.05])); want[s+'UpLeg']=_turn(E-S,e-S1); want[s+'Leg']=_turn(Wr-E,w-e); want[s+'Foot']=_ax((0,0,1),8 if s=='Left' else -30); want[s+'ToeBase']=want[s+'Foot']
    go('Hips'); Rm=np.stack(R); o=np.einsum('bij,vj->vbi',Rm,V)+(H-np.einsum('bij,bj->bi',Rm,J))[None]; return (o*W[...,None]).sum(1),z,(g,Ra)
def figure(bpy,name='enemy',**k):
    """red soldier with a rifle, feet at the origin, looking along -y (towards a lens that looks along +y). One object."""
    V,z,(g,Ra)=posed(**k); F=z['F']; rv,rf=rifle(); rv=rv@Ra.T+g; n=len(V); flip=np.array([-1,-1,1.]); A=np.concatenate([V,rv])*flip; me=bpy.data.meshes.new(name); me.from_pydata(A.tolist(),[],[tuple(map(int,f)) for f in F]+[tuple(int(i)+n for i in f) for f in rf]); me.update(); o=bpy.data.objects.new(name,me); bpy.context.scene.collection.objects.link(o)
    u=me.uv_layers.new(name='uv'); u.data.foreach_set('uv',np.concatenate([z['UV'].reshape(-1,2),np.full((len(rf)*4,2),.01)]).astype(np.float32).ravel()); me.polygons.foreach_set('use_smooth',[True]*len(F)+[False]*len(rf))
    m=bpy.data.materials.new('red'); m.use_nodes=True; nt=m.node_tree; b=nt.nodes['Principled BSDF']; im=nt.nodes.new('ShaderNodeTexImage'); im.image=bpy.data.images.load(os.path.abspath('projects/film02/tmp/bul/vanguard_vanguard_diffuse_tga.png')); bw=nt.nodes.new('ShaderNodeRGBToBW'); nt.links.new(im.outputs[0],bw.inputs[0]); r=nt.nodes.new('ShaderNodeValToRGB'); e=r.color_ramp.elements; e[0].position=.02; e[0].color=(.16,.0,.012,1); e[1].position=.55; e[1].color=(.95,.02,.07,1); nt.links.new(bw.outputs[0],r.inputs[0]); nt.links.new(r.outputs[0],b.inputs['Base Color']); nt.links.new(r.outputs[0],b.inputs['Emission Color']); b.inputs['Emission Strength'].default_value=.42; b.inputs['Roughness'].default_value=.5; me.materials.append(m)
    gm=bpy.data.materials.new('redgun'); gm.use_nodes=True; b=gm.node_tree.nodes['Principled BSDF']; b.inputs['Base Color'].default_value=(.30,.0,.02,1); b.inputs['Emission Color'].default_value=(.5,.0,.03,1); b.inputs['Emission Strength'].default_value=.25; me.materials.append(gm); me.polygons.foreach_set('material_index',[0]*len(F)+[1]*len(rf)); return o
def bullet(bpy,nick='',tex='projects/film02/tmp/bul/nick.png'):
    P=[(0,0),(0,.100),(.012,.112),(.13,.143),(.16,.145),(.395,.145),(.405,.138),(.43,.138),(.44,.145),(.56,.145),(.66,.137),(.76,.115),(.86,.078),(.93,.047),(.975,.024),(.995,.012),(1.0,0)]; Q=[]
    for (a,r),(b,s) in zip(P[:-1],P[1:]): k=max(int((b-a)/.012),1); Q+=[(a+(b-a)*i/k,r+(s-r)*i/k) for i in range(k)]
    Q.append(P[-1]); N=192; V=[];uv=[]
    for x,r in Q:
        for j in range(N):
            a=2*math.pi*j/N; g=0
            if .14<x<.58: t=((a/(2*math.pi)*6-x*1.1)%1); g=.0045*(1/(1+math.exp((abs(t-.5)-.13)*70)))*min((x-.14)/.02,(.58-x)/.03,1)
            V.append(((r-g)*math.cos(a),x,(r-g)*math.sin(a))); uv.append((j/N,x))
    F=[(i*N+j,i*N+(j+1)%N,(i+1)*N+(j+1)%N,(i+1)*N+j) for i in range(len(Q)-1) for j in range(N)]; o=_mesh(bpy,'bullet',V,F,None,True); me=o.data; u=me.uv_layers.new(name='uv')
    for p in me.polygons:
        c=[me.loops[l].vertex_index for l in p.loop_indices]; js=[v%N for v in c]
        for l,v,j in zip(p.loop_indices,c,js): u.data[l].uv=((j if not (max(js)-min(js)>2 and j<3) else j+N)/N,uv[v][1])
    m=bpy.data.materials.new('gold'); m.use_nodes=True; nt=m.node_tree; b=nt.nodes['Principled BSDF']; b.inputs['Metallic'].default_value=1; b.inputs['Roughness'].default_value=.20; b.inputs['Base Color'].default_value=(1.,.60,.20,1)
    if os.path.exists(tex):
        im=nt.nodes.new('ShaderNodeTexImage'); im.image=bpy.data.images.load(os.path.abspath(tex)); im.image.colorspace_settings.name='Non-Color'; mx=nt.nodes.new('ShaderNodeMix'); mx.data_type='RGBA'; mx.inputs[6].default_value=(1.,.60,.20,1); mx.inputs[7].default_value=(.05,.015,.01,1); nt.links.new(im.outputs['Color'],mx.inputs[0]); nt.links.new(mx.outputs[2],b.inputs['Base Color']); bp=nt.nodes.new('ShaderNodeBump'); bp.inputs['Strength'].default_value=.6; bp.inputs['Distance'].default_value=.01; bp.invert=True; nt.links.new(im.outputs['Color'],bp.inputs['Height']); nt.links.new(bp.outputs[0],b.inputs['Normal'])
    me.materials.append(m); return o
