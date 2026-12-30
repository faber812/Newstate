"""Once: soldier.npz (rest vertices, faces, uv, weights, joints) and its picture, from the free model."""
import sys,numpy as np,bpy,addon_utils
G='projects/film02/lab/models3d/'; O='projects/film02/tmp/bul/'
bpy.ops.wm.read_factory_settings(use_empty=True); addon_utils.enable('io_scene_gltf2',default_set=False); bpy.ops.import_scene.gltf(filepath=G+'Soldier.glb'); arm=[o for o in bpy.data.objects if o.type=='ARMATURE'][0]
for o in bpy.data.objects:
    if o.animation_data: o.animation_data_clear()
from mathutils import Matrix
for b in arm.pose.bones: b.matrix_basis=Matrix()
bpy.context.view_layer.update(); names=[b.name for b in arm.pose.bones]; ix={n:i for i,n in enumerate(names)}; J=np.array([(arm.matrix_world@b.head)[:] for b in arm.pose.bones]); par=np.array([ix[b.parent.name] if b.parent else -1 for b in arm.pose.bones]); V=[];F=[];UV=[];W=[];M=[]
for o in [o for o in bpy.data.objects if o.type=='MESH' and o.name.startswith('vanguard')]:
    dg=bpy.context.evaluated_depsgraph_get(); e=o.evaluated_get(dg); me=e.to_mesh(); n=sum(len(v) for v in V); v=np.array([(o.matrix_world@x.co)[:] for x in me.vertices]); w=np.zeros((len(v),len(names)),np.float32); gn=[g.name for g in o.vertex_groups]
    for i,x in enumerate(o.data.vertices):
        for g in x.groups: w[i,ix[gn[g.group]]]=g.weight
    w/=w.sum(1,keepdims=True)+1e-9; me.calc_loop_triangles(); f=np.array([t.vertices[:] for t in me.loop_triangles]); u=np.array([[me.uv_layers[0].data[l].uv[:] for l in t.loops] for t in me.loop_triangles]); V.append(v); F.append(f+n); UV.append(u); W.append(w); M.append(np.full(len(f),len(M))); print(o.name,len(v),len(f),v.min(0),v.max(0),[m.name for m in o.data.materials])
for im in bpy.data.images: print(im.name,im.size[:]); im.filepath_raw=O+f'{im.name.replace(" ","_").split(".")[0]}.png'; im.file_format='PNG'; im.save()
np.savez(O+'soldier.npz',V=np.concatenate(V),F=np.concatenate(F),UV=np.concatenate(UV),W=np.concatenate(W),M=np.concatenate(M),J=J,par=par,names=np.array(names))
