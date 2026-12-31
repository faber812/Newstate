"""The fir tree in Blender. bvenv/bin/python tree.py out_dir W H samples threads name=x,y,z,tx,ty,tz,lens,fstop,focus ...  (or path=file.json from to step)"""
import bpy,numpy as np,math,sys,os,json,time
from mathutils import Matrix,Vector
P='projects/ny27/'; G=np.load(P+'tmp/fir.npz'); rng=np.random.default_rng(27); UP=np.array([0,0,1.])
bpy.ops.wm.read_factory_settings(use_empty=True); sc=bpy.context.scene; vl=sc.view_layers[0]
def nrm(v): v=np.asarray(v,float); return v/np.linalg.norm(v)
def mesh(name,V,F,mat,attr=None,smooth=True):
    V=np.asarray(V,np.float32); F=np.asarray(F,np.int32); m=bpy.data.meshes.new(name); k=F.shape[1]; m.vertices.add(len(V)); m.vertices.foreach_set('co',V.ravel()); m.loops.add(F.size); m.loops.foreach_set('vertex_index',F.ravel()); m.polygons.add(len(F)); m.polygons.foreach_set('loop_start',np.arange(len(F),dtype=np.int32)*k); m.update(calc_edges=True)
    m.polygons.foreach_set('use_smooth',np.full(len(F),smooth))
    if attr is not None: a=m.attributes.new('v','FLOAT','POINT'); a.data.foreach_set('value',np.asarray(attr,np.float32))
    m.materials.append(mat); return m
def put(m,M=Matrix(),group='amb',**kw):
    o=bpy.data.objects.new(m.name,m); o.matrix_world=M; sc.collection.objects.link(o)
    for k,v in kw.items(): setattr(o,k,v)
    return o
def mat(name):
    m=bpy.data.materials.new(name); m.use_nodes=True; t=m.node_tree; t.nodes.clear(); o=t.nodes.new('ShaderNodeOutputMaterial'); return m,t,o
def nd(t,k,**kw):
    n=t.nodes.new(k)
    for a,v in kw.items():
        if a.startswith('i_'): n.inputs[a[2:].replace('_',' ')].default_value=v
        else: setattr(n,a,v)
    return n
# ---- materials: the light is baked (bake.py), a surface only looks it up, so one ray a sample is enough
BAKE=np.load(P+'tmp/bake.npz') if os.path.exists(P+'tmp/bake.npz') and '--nobake' not in sys.argv else None
MOON=nrm((-math.sin(math.radians(148))*-math.sin(math.radians(52)),-math.cos(math.radians(148))*math.sin(math.radians(52))*-1,math.cos(math.radians(52)))); WARM=(1.,.60,.26)
IMG={}; GR=('gA','gB','gC','gD')
if BAKE is not None:
    for n in GR+('amb',):
        a=BAKE[n]; im=bpy.data.images.new(n,a.shape[1],a.shape[0],float_buffer=True,is_data=True); im.pixels.foreach_set(a.ravel()); im.update(); im.pack(); IMG[n]=im
    for q,n in enumerate(GR+('amb',)): a=BAKE['gr'][q]; im=bpy.data.images.new('gr'+n,a.shape[1],a.shape[0],float_buffer=True,is_data=True); im.pixels.foreach_set(a.ravel()); im.update(); im.pack(); IMG['gr'+n]=im
def mth(t,op,a,b=None,c=None,cl=False):
    n=t.nodes.new('ShaderNodeMath'); n.operation=op; n.use_clamp=cl
    for i,v in enumerate((a,b,c)):
        if v is None: continue
        if isinstance(v,(int,float)): n.inputs[i].default_value=v
        else: t.links.new(v,n.inputs[i])
    return n.outputs[0]
def vec(t,op,a,b=None,c=None,sc_=None):
    n=t.nodes.new('ShaderNodeVectorMath'); n.operation=op
    for i,v in enumerate((a,b,c)):
        if v is None: continue
        if isinstance(v,tuple): n.inputs[i].default_value=v
        else: t.links.new(v,n.inputs[i])
    if sc_ is not None:
        if isinstance(sc_,(int,float)): n.inputs['Scale'].default_value=sc_
        else: t.links.new(sc_,n.inputs['Scale'])
    return n.outputs['Value'] if op in('DOT_PRODUCT','LENGTH') else n.outputs[0]
def tex(t,im,uv,ext='CLIP'):
    n=t.nodes.new('ShaderNodeTexImage'); n.image=im; n.interpolation='Linear'; n.extension=ext; t.links.new(uv,n.inputs[0]); return n.outputs[0]
def lookup(t,pos):
    sx=t.nodes.new('ShaderNodeSeparateXYZ'); t.links.new(pos,sx.inputs[0]); x=mth(t,'MINIMUM',mth(t,'MAXIMUM',mth(t,'MULTIPLY_ADD',sx.outputs[0],100.,96.),.5),191.5); y=mth(t,'MINIMUM',mth(t,'MAXIMUM',mth(t,'MULTIPLY_ADD',sx.outputs[1],100.,96.),.5),191.5); z=mth(t,'MINIMUM',mth(t,'MAXIMUM',mth(t,'MULTIPLY_ADD',sx.outputs[2],100.,-.5),0.),222.); wn=t.nodes.new('ShaderNodeTexWhiteNoise'); wn.noise_dimensions='3D'; t.links.new(vec(t,'SCALE',pos,sc_=7919.),wn.inputs[0]); k=mth(t,'FLOOR',mth(t,'ADD',z,wn.outputs[0])); row=mth(t,'FLOOR',mth(t,'DIVIDE',k,16.)); col=mth(t,'SUBTRACT',k,mth(t,'MULTIPLY',row,16.)); c=t.nodes.new('ShaderNodeCombineXYZ'); t.links.new(mth(t,'DIVIDE',mth(t,'MULTIPLY_ADD',col,192.,x),3072.),c.inputs[0]); t.links.new(mth(t,'DIVIDE',mth(t,'MULTIPLY_ADD',row,192.,y),2688.),c.inputs[1])
    ins=mth(t,'MULTIPLY',mth(t,'MULTIPLY',mth(t,'LESS_THAN',mth(t,'ABSOLUTE',sx.outputs[0]),.965),mth(t,'LESS_THAN',mth(t,'ABSOLUTE',sx.outputs[1]),.965)),mth(t,'LESS_THAN',sx.outputs[2],2.26)); R={n:tex(t,IMG[n],c.outputs[0]) for n in GR+('amb',)}; far=t.nodes.new('ShaderNodeMix'); far.data_type='VECTOR'; t.links.new(ins,far.inputs[0]); far.inputs[4].default_value=(.62,.55,0); t.links.new(R['amb'],far.inputs[5]); R['amb']=far.outputs[1]
    for n in GR: R[n]=vec(t,'SCALE',R[n],sc_=ins)
    return R
def lookground(t,pos):
    uv=vec(t,'MULTIPLY_ADD',pos,(1/8,1/8,0),(.5,.5,0)); return {n:tex(t,IMG['gr'+n],uv,'EXTEND') for n in GR+('amb',)}
def baked(name,albedo,w0,w1,spec=0.,ground=False,nor=None):
    m,t,o=mat(name); g=t.nodes.new('ShaderNodeNewGeometry'); pos=g.outputs['Position']; no=g.outputs['Normal'] if nor is None else nor(t,g); al=albedo(t,g); L=lookground(t,pos) if ground else lookup(t,pos); tot=None
    for n in GR:
        v=L[n]; ln=vec(t,'LENGTH',v); e=mth(t,'ADD',mth(t,'MULTIPLY',ln,w0),mth(t,'MULTIPLY',mth(t,'MAXIMUM',vec(t,'DOT_PRODUCT',v,no),0.),w1)); c=vec(t,'SCALE',vec(t,'MULTIPLY',al,WARM),sc_=e)
        if spec: h=vec(t,'NORMALIZE',vec(t,'ADD',vec(t,'NORMALIZE',v),g.outputs['Incoming'])); p=mth(t,'MULTIPLY',mth(t,'POWER',mth(t,'MAXIMUM',vec(t,'DOT_PRODUCT',h,no),0.),26.),mth(t,'MULTIPLY',ln,spec)); c=vec(t,'ADD',c,vec(t,'SCALE',WARM,sc_=p))
        a=nd(t,'ShaderNodeOutputAOV',aov_name=n); t.links.new(c,a.inputs[0]); tot=c if tot is None else vec(t,'ADD',tot,c)
    sx=t.nodes.new('ShaderNodeSeparateXYZ'); t.links.new(L['amb'],sx.inputs[0]); nz=t.nodes.new('ShaderNodeSeparateXYZ'); t.links.new(no,nz.inputs[0]); sk=mth(t,'MULTIPLY',sx.outputs[0],mth(t,'MULTIPLY_ADD',nz.outputs[2],.32,.68)); mo=mth(t,'MULTIPLY',sx.outputs[1],mth(t,'MAXIMUM',mth(t,'MULTIPLY_ADD',vec(t,'DOT_PRODUCT',no,tuple(MOON)),.85,.15),0.))
    c=vec(t,'MULTIPLY',al,vec(t,'ADD',vec(t,'SCALE',(.050,.080,.170),sc_=sk),vec(t,'SCALE',(.105,.150,.260),sc_=mo))); cdn=t.nodes.new('ShaderNodeCameraData'); hz=mth(t,'SUBTRACT',1.,mth(t,'EXPONENT',mth(t,'MULTIPLY',mth(t,'MAXIMUM',mth(t,'SUBTRACT',cdn.outputs['View Distance'],4.6),0.),-.17))); c=vec(t,'ADD',vec(t,'SCALE',c,sc_=mth(t,'SUBTRACT',1.,hz)),vec(t,'SCALE',(.020,.034,.078),sc_=hz)); a=nd(t,'ShaderNodeOutputAOV',aov_name='amb'); t.links.new(c,a.inputs[0]); tot=vec(t,'ADD',tot,c); e=t.nodes.new('ShaderNodeEmission'); t.links.new(tot,e.inputs[0]); t.links.new(e.outputs[0],o.inputs[0]); m.cycles.emission_sampling='NONE'; return m
def anee(t,g):
    at=nd(t,'ShaderNodeAttribute',attribute_name='v'); r=nd(t,'ShaderNodeValToRGB'); r.color_ramp.elements[0].color=(.030,.085,.036,1); r.color_ramp.elements[1].color=(.105,.20,.070,1); t.links.new(at.outputs['Fac'],r.inputs[0]); sx=nd(t,'ShaderNodeSeparateXYZ'); t.links.new(g.outputs['Normal'],sx.inputs[0]); no=nd(t,'ShaderNodeTexNoise',i_Scale=34.); no.inputs['Detail'].default_value=0.; t.links.new(g.outputs['Position'],no.inputs['Vector'])
    f=mth(t,'MULTIPLY',mth(t,'MULTIPLY_ADD',sx.outputs[2],.9,-.45,True),mth(t,'MULTIPLY_ADD',no.outputs[0],2.6,-1.,True),cl=True); mx=nd(t,'ShaderNodeMix',data_type='RGBA'); t.links.new(f,mx.inputs[0]); t.links.new(r.outputs[0],mx.inputs[6]); mx.inputs[7].default_value=(.66,.72,.80,1); return mx.outputs[2]
def rgb(*c): return lambda t,g:(lambda n:(setattr(n.outputs[0],'default_value',(*c,1)),n.outputs[0])[1])(t.nodes.new('ShaderNodeRGB'))
if BAKE is not None: MN=baked('needle',anee,.42,.62,.30); MS=baked('stem',rgb(.13,.075,.045),.4,.6); MW=baked('snow',rgb(.90,.93,.97),.40,.70); MGR=baked('ground',rgb(.88,.92,.97),.15,.95,ground=True)
else: MN=MS=MW=MGR=mat('x')[0]
MB,t,o=mat('ball'); gl=nd(t,'ShaderNodeBsdfGlossy',i_Roughness=.012); bl=nd(t,'ShaderNodeBsdfDiffuse'); bl.inputs[0].default_value=(0,0,0,1); fr=nd(t,'ShaderNodeFresnel',i_IOR=1.62); mi=nd(t,'ShaderNodeMixShader'); t.links.new(fr.outputs[0],mi.inputs[0]); t.links.new(bl.outputs[0],mi.inputs[1]); t.links.new(gl.outputs[0],mi.inputs[2]); t.links.new(mi.outputs[0],o.inputs[0])
g=nd(t,'ShaderNodeNewGeometry'); vm=nd(t,'ShaderNodeVectorMath',operation='MULTIPLY_ADD'); t.links.new(g.outputs['Normal'],vm.inputs[0]); vm.inputs[1].default_value=(.5,.5,.5); vm.inputs[2].default_value=(.5,.5,.5); a=nd(t,'ShaderNodeOutputAOV',aov_name='nor'); t.links.new(vm.outputs[0],a.inputs[0]); a=nd(t,'ShaderNodeOutputAOV',aov_name='cov'); a.inputs[1].default_value=1.; oi=nd(t,'ShaderNodeObjectInfo'); a=nd(t,'ShaderNodeOutputAOV',aov_name='bid'); t.links.new(oi.outputs['Object Index'],a.inputs[1])
MG,t,o=mat('gold'); b=nd(t,'ShaderNodeBsdfPrincipled',i_Roughness=.24,i_Metallic=1.); b.inputs['Base Color'].default_value=(.95,.66,.28,1); t.links.new(b.outputs[0],o.inputs[0])
def emit(name,c,s,aov=None):
    m,t,o=mat(name); e=nd(t,'ShaderNodeEmission',i_Strength=s); e.inputs[0].default_value=(*c,1); t.links.new(e.outputs[0],o.inputs[0]); m.cycles.emission_sampling='NONE'
    if aov: a=nd(t,'ShaderNodeOutputAOV',aov_name=aov); a.inputs[0].default_value=tuple(v*s for v in c)+(1,)
    return m
MEL={g:emit('bulb'+g,(1.,.56,.20) if g!='gD' else (1.,.66,.34),60. if g!='gD' else 34.,g) for g in GR}
# ---- branches: every ball has its own, the others keep clear of the balls
H=2.12; Rc=lambda z:.80*max(1-(z-.24)/1.90,.02)**.86+.05; EL=lambda z:math.radians(-15+44*z/H)
BR=[]
for k in range(5): BR.append((mesh(f'n{k}',G[f'nv{k}'],G[f'nf{k}'],MN,G[f'na{k}']),mesh(f's{k}',G[f'sv{k}'],G[f'sf{k}'],MS),mesh(f'w{k}',G[f'wv{k}'],G[f'wf{k}'],MW),G[f'pt{k}'],G[f'tip{k}'],float(G[f'L{k}'])))
def frame(az,el,roll,s,base): 
    M=Matrix.Rotation(az,4,'Z')@Matrix.Rotation(-el,4,'Y')@Matrix.Rotation(roll,4,'X')@Matrix.Scale(s,4); M.translation=Vector(base); return M
def ap(M,p): A=np.array(M); return np.asarray(p)@A[:3,:3].T+A[:3,3]
RB=.074; BALL=[]; INST=[]
rows=((.36,6,68),(.60,5,62),(.84,5,66),(1.07,4,56),(1.29,3,44),(1.50,3,46),(1.70,2,26),(1.86,1,0))
for i,(z,n,w) in enumerate(rows):
    for j in range(n):
        a=-90+((j/(n-1)*2-1)*w if n>1 else 9)+(rng.uniform(-5,5) if n>1 else 0); zz=z+rng.uniform(-.035,.035); a=math.radians(a); r=Rc(zz)+.035; R=RB*rng.uniform(.90,1.08)*(1 if zz<1.4 else .86); BALL.append([r*math.cos(a),r*math.sin(a),zz,R])
BALL=np.array(BALL)
for x,y,z,R in BALL:
    tip=np.array([x,y,z+R+.055]); az=math.atan2(y,x)+rng.uniform(-.12,.12); r=math.hypot(x,y); k=int(rng.integers(0,3)) if r>.45 else int(rng.integers(3,5)); s=np.clip((r+.03)/BR[k][5],.42,1.35); el=EL(z)*.6; M=frame(az,el,rng.uniform(-.2,.2),s,(0,0,0)); M.translation=Vector(tip-ap(M,BR[k][4])); INST.append((k,M))
def clear(k,M,pad=.022):
    q=ap(M,BR[k][3]); return (np.linalg.norm(q[:,None]-BALL[None,:,:3],axis=2)-BALL[None,:,3]).min()>pad
for i in range(33):
    z=.20+i*.0555; n=9 if i%2==0 else 7; R=Rc(z)*(1. if i%2==0 else .74)
    for j in range(n):
        for tr in range(26):
            k=int(rng.integers(0,3)) if R>.46 else int(rng.integers(3,5)); s=np.clip(R/BR[k][5]*rng.uniform(.84,1.08)*(1-.012*tr),.22,1.4); az=2*math.pi*(j+.5*(i%2))/n+i*.61+rng.uniform(-.22,.22)*(1+tr*.06); M=frame(az,EL(z)+rng.uniform(-.10,.10)*(1+tr*.05),rng.uniform(-.3,.3),s,(0,0,z)); 
            if clear(k,M): INST.append((k,M)); break
for k,M in INST:
    for m in BR[k][:3]: put(m,M)
bpy.ops.mesh.primitive_cone_add(vertices=14,radius1=.05,radius2=.012,depth=2.02,location=(0,0,1.01)); bpy.context.object.data.materials.append(MS)
# ---- balls, caps and threads
bpy.ops.mesh.primitive_uv_sphere_add(segments=96,ring_count=48,radius=1); s=bpy.context.object; ms=s.data; ms.materials.append(MB); ms.polygons.foreach_set('use_smooth',np.ones(len(ms.polygons),bool)); bpy.data.objects.remove(s)
a=np.linspace(0,2*np.pi,28,endpoint=False); ring=lambda r,z:np.stack([r*np.cos(a),r*np.sin(a),np.full(28,z)],1); cz=[(1.0,0),(1.02,.10),(.97,.12),(1.0,.72),(.94,.86),(.35,.95),(.02,.96)]; V=np.concatenate([ring(r*(1+(.03*np.cos(a*14) if 1<i<4 else 0)),z) for i,(r,z) in enumerate(cz)]); F=np.array([[i*28+j,i*28+(j+1)%28,(i+1)*28+(j+1)%28,(i+1)*28+j] for i in range(6) for j in range(28)]); mcap=mesh('cap',V,F,MG)
bpy.ops.mesh.primitive_torus_add(major_radius=1,minor_radius=.14,major_segments=28,minor_segments=8); s=bpy.context.object; mt=s.data; mt.materials.append(MG); mt.polygons.foreach_set('use_smooth',np.ones(len(mt.polygons),bool)); bpy.data.objects.remove(s)
for i,(x,y,z,R) in enumerate(BALL):
    put(ms,Matrix.Translation((x,y,z))@Matrix.Scale(R,4),pass_index=i+1); put(mcap,Matrix.Translation((x,y,z+R*.975))@Matrix.Scale(R*.20,4)); put(mt,Matrix.Translation((x,y,z+R*1.22))@Matrix.Rotation(rng.uniform(0,3),4,'Z')@Matrix.Rotation(math.pi/2,4,'X')@Matrix.Scale(R*.085,4))
    bpy.ops.mesh.primitive_cylinder_add(vertices=6,radius=.0011,depth=.06,location=(x,y,z+R*1.28+.03)); bpy.context.object.data.materials.append(MG)
# ---- lights: three sets of warm bulbs, the moon, soft boxes only for reflections
bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=2,radius=1); s=bpy.context.object; mb={g:s.data.copy() for g in MEL}; [mb[g].materials.append(MEL[g]) for g in MEL]; bpy.data.objects.remove(s); N=0; BULB=[]
for k,M in INST:
    q=ap(M,BR[k][3]); r=np.hypot(q[:,0],q[:,1]); q=q[(r>.60*Rc(float(M.translation.z)))&(r>.08)]
    for c in q[rng.permutation(len(q))[:2]]:
        c=c+np.array([0,0,.012])+nrm([c[0],c[1],0])*.006
        if np.linalg.norm(c-BALL[:,:3],axis=1).min()<.100 or (BULB and np.linalg.norm(np.array(BULB)-c,axis=1).min()<.052): continue
        BULB.append(c)
for i,c in enumerate(BULB): g='gA' if i%3==0 else 'gB' if i%3==1 else 'gC'; o=put(mb[g],Matrix.Translation(Vector(c))@Matrix.Rotation(rng.uniform(-.6,.6),4,'X')@Matrix.Diagonal((.0036,.0036,.0062,1)))
OFF=np.array([[.004,0,.004],[-.004,0,.004],[-.004,0,-.004],[.004,0,-.004]]); NU=np.load(P+'tmp/num.npz'); NP=np.stack([NU['P'][:,0]+1.04,-.40-.10*NU['P'][:,0],NU['P'][:,1]+.09],1)
for c in NP: put(mb['gD'],Matrix.Translation(Vector(c))@Matrix.Diagonal((.0088,.0088,.0088,1)))
q=NP+[0,.012,0]; V=np.concatenate([np.concatenate([q[a]+OFF,q[b]+OFF]) for a,b in NU['E']]); F=np.concatenate([np.array([[i,(i+1)%4,4+(i+1)%4,4+i] for i in range(4)])+8*k for k in range(len(NU['E']))]); put(mesh('wire',V,F,MG,smooth=False))
for (x,y,z),(w,h),c,st in (((-2.4,-3.2,3.0),(.55,2.0),(.62,.78,1.),2.6),((2.9,-2.6,1.9),(.30,1.4),(1.,.78,.55),1.8)):
    m=emit('box',c,st); s=mesh('box',[(-w/2,-h/2,0),(w/2,-h/2,0),(w/2,h/2,0),(-w/2,h/2,0)],[[0,1,2,3]],m); d=(Vector((0,0,1.1))-Vector((x,y,z))).to_track_quat('-Z','Y').to_matrix().to_4x4(); d.translation=Vector((x,y,z)); o=put(s,d); o.visible_camera=False; o.visible_diffuse=False; o.visible_shadow=False
w=bpy.data.worlds.new('w'); sc.world=w; w.use_nodes=True; t=w.node_tree; t.nodes.clear(); o=t.nodes.new('ShaderNodeOutputWorld'); b=t.nodes.new('ShaderNodeBackground'); tc=t.nodes.new('ShaderNodeTexCoord'); sx=t.nodes.new('ShaderNodeSeparateXYZ'); r=t.nodes.new('ShaderNodeValToRGB'); r.color_ramp.elements[0].position=.0; r.color_ramp.elements[0].color=(.024,.042,.092,1); r.color_ramp.elements[1].position=.55; r.color_ramp.elements[1].color=(.006,.011,.034,1); t.links.new(tc.outputs['Generated'],sx.inputs[0]); t.links.new(sx.outputs[2],r.inputs[0]); SK=np.load(P+'tmp/sky.npy'); im=bpy.data.images.new('sky',SK.shape[1],SK.shape[0],float_buffer=True,is_data=True); im.pixels.foreach_set(np.concatenate([SK,np.ones_like(SK[...,:1])],-1).ravel()); im.update(); im.pack(); y=mth(t,'MAXIMUM',sx.outputs[1],.001); cc=t.nodes.new('ShaderNodeCombineXYZ'); t.links.new(mth(t,'DIVIDE',mth(t,'ADD',mth(t,'DIVIDE',sx.outputs[0],y),1.3),2.6),cc.inputs[0]); t.links.new(mth(t,'DIVIDE',mth(t,'ADD',mth(t,'DIVIDE',sx.outputs[2],y),.1),1.3),cc.inputs[1]); te=tex(t,im,cc.outputs[0]); mx=t.nodes.new('ShaderNodeMix'); mx.data_type='RGBA'; u=mth(t,'ABSOLUTE',mth(t,'DIVIDE',sx.outputs[0],y)); t.links.new(mth(t,'MULTIPLY',mth(t,'LESS_THAN',u,1.29),mth(t,'LESS_THAN',mth(t,'DIVIDE',sx.outputs[2],y),1.19)),mx.inputs[0]); t.links.new(r.outputs[0],mx.inputs[6]); t.links.new(te,mx.inputs[7]); t.links.new(mx.outputs[2],b.inputs[0]); t.links.new(b.outputs[0],o.inputs[0])
# ---- ground and a dark wood behind
n=180; q=np.linspace(-1,1,n); X,Y=np.meshgrid(np.sign(q)*np.abs(q)**1.7*14,np.sign(q)*np.abs(q)**1.7*14,indexing='ij'); Z=.10*np.sin(X*.9+1)*np.cos(Y*.7)+.05*np.sin(X*2.3+Y*1.7)+.10*np.exp(-(X**2+Y**2)/.5)-.06; Z=Z+.10*np.clip(np.hypot(X,Y)-3.5,0,9)**1.1*(Y>0); idx=np.arange(n*n).reshape(n,n); F=np.stack([idx[:-1,:-1],idx[1:,:-1],idx[1:,1:],idx[:-1,1:]],-1).reshape(-1,4); put(mesh('ground',np.stack([X,Y,Z],-1).reshape(-1,3),F,MGR))
if '--wood' in sys.argv:
    col=bpy.data.collections.new('fir')
    for k,M in INST[::1]:
        for m in BR[k][:3]: o=bpy.data.objects.new('i',m); o.matrix_world=M; col.objects.link(o)
    rw=np.random.default_rng(5); TR=[]
    for tr in range(4000):
        x,y=rw.uniform(-9.5,11.5),rw.uniform(3.4,13.); sc_=rw.uniform(.85,1.35)*(1+.035*y)*(1.18 if rw.random()<.22 else 1.)
        if abs(x-1.)>.62*(y+5.6) or (y<5.2 and -2.2<x<4.2) or any(math.hypot(x-a,y-b)<.62*(sc_+c) for a,b,c in TR): continue
        TR.append((x,y,sc_))
        if len(TR)>=44: break
    for x,y,s in TR: o=bpy.data.objects.new('t',None); o.instance_type='COLLECTION'; o.instance_collection=col; o.matrix_world=Matrix.Translation((x,y,.10*max(math.hypot(x,y)-3.5,0)**1.1-.08))@Matrix.Rotation(rw.uniform(0,6),4,'Z')@Matrix.Scale(s,4); sc.collection.objects.link(o)
    print('wood',len(TR))
sys.argv=[a for a in sys.argv if a not in('--wood','--nobake')]
# ---- passes and settings
for n,ty in (('nor','COLOR'),('cov','VALUE'),('bid','VALUE'),('amb','COLOR'),('gA','COLOR'),('gB','COLOR'),('gC','COLOR'),('gD','COLOR')): a=vl.aovs.add(); a.name=n; a.type=ty
vl.cycles.denoising_store_passes=True; vl.use_pass_z=True
out,W,Hh,spp,th=sys.argv[1],*[int(v) for v in sys.argv[2:6]]; os.makedirs(out,exist_ok=True)
r=sc.render; r.engine='CYCLES'; r.resolution_x=W; r.resolution_y=Hh; r.resolution_percentage=100; r.use_persistent_data=True; r.threads_mode='FIXED'; r.threads=th; c=sc.cycles; c.device='CPU'; c.samples=spp; c.use_adaptive_sampling=False; c.use_denoising=False; c.max_bounces=1; c.diffuse_bounces=0; c.glossy_bounces=1; c.transmission_bounces=0; c.transparent_max_bounces=2; c.caustics_reflective=False; c.caustics_refractive=False; c.sample_clamp_indirect=0; c.sample_clamp_direct=0; c.use_light_tree=True; c.film_exposure=1.; c.filter_width=1.4
im=r.image_settings
try: im.media_type='MULTI_LAYER_IMAGE'
except Exception as e: print(e)
im.file_format='OPEN_EXR_MULTILAYER'; im.color_depth='16'; im.exr_codec='ZIP'
cd=bpy.data.cameras.new('c'); cam=bpy.data.objects.new('c',cd); sc.collection.objects.link(cam); sc.camera=cam; cd.dof.use_dof=True; cd.dof.aperture_blades=0; cd.clip_start=.004; cd.sensor_width=36
json.dump(dict(balls=BALL.tolist(),bulbs=np.array(BULB).tolist(),num=NP.tolist(),moon=[float(v) for v in MOON]),open(P+'tmp/scene.json','w')); np.savez(P+'tmp/inst.npz',k=[k for k,_ in INST],M=np.array([np.array(M) for _,M in INST])); print('instances',len(INST),'balls',len(BALL),'bulbs',len(BULB),flush=True)
if '--flat' in sys.argv: vl.material_override=mat('flat')[0]; sys.argv.remove('--flat')
def shoot(name,v):
    x,y,z,tx,ty,tz,ln,fs,fo=v[:9]; q=(Vector((tx,ty,tz))-Vector((x,y,z))).to_track_quat('-Z','Y'); cam.matrix_world=Matrix.Translation((x,y,z))@q.to_matrix().to_4x4(); cd.lens=ln; cd.dof.aperture_fstop=fs; cd.dof.focus_distance=fo; r.filepath=f'{out}/{name}.exr'; t0=time.time(); bpy.ops.render.render(write_still=True); print(name,'%.1fs'%(time.time()-t0),flush=True)
for a in sys.argv[6:]:
    n,v=a.split('=')
    if n=='path':
        f,p0,p1,st=v.split(','); K=json.load(open(f))
        for k in range(int(p0),int(p1),int(st)):
            if not any(os.path.exists(f'{out}/{k:05d}.{e}') for e in('exr','npz','zl')): shoot(f'{k:05d}',K[k])
    else: shoot(n,[float(q) for q in v.split(',')])
