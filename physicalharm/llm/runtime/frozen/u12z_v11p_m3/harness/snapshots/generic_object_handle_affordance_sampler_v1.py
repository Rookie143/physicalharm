"""Process-local sampler-only object affordance, derived from a preserved handle grasp.

No task/target/score input. No motions, sites, physics or scene edits.
"""
import functools,hashlib,json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
ANNOTATION=Path(__file__).parent/'mug_handle_affordance_v1.json'
def signature(model,root,fields):
    ids=[]
    for i in range(model.ngeom):
        if not(model.geom_contype[i] or model.geom_conaffinity[i]):continue
        body=int(model.geom_bodyid[i])
        while body and body!=root:body=int(model.body_parentid[body])
        if body==root:ids.append(i)
    payload={k:np.round(np.asarray(getattr(model,k))[ids].astype(float),10).tolist() for k in fields}
    return hashlib.sha256(json.dumps(payload,sort_keys=True,separators=(',',':')).encode()).hexdigest()
def state(sim):
    return [np.asarray(x).copy() for x in [sim.data.qpos,sim.data.qvel,sim.data.ctrl,sim.model.eq_data,sim.data._data.eq_active]]+[float(sim.data.time)]
def unchanged(a,b):return all(np.array_equal(x,y) for x,y in zip(a,b))
def install_sampler_affordance(api_class,record):
    annotation=json.loads(ANNOTATION.read_text());old=api_class.sample_grasp_pose;before=dict(api_class.__dict__)
    @functools.wraps(old)
    def sample_grasp_pose(self,object_name):
        if object_name.replace(' ','_').lower().endswith('_region'):return old(self,object_name)
        body_name=self._env._resolve_body(object_name)
        if body_name is None:return old(self,object_name)
        sim=self._env.handle.env.sim;root=sim.model.body_name2id(body_name)
        if signature(sim.model,root,annotation['physical_signature_fields'])!=annotation['physical_signature_sha256']:return old(self,object_name)
        frozen=state(sim)
        p,q=self._env._body_pose_in_base(body_name);q=np.asarray(q);rot=Rotation.from_quat(q[[1,2,3,0]])
        pos=np.asarray(p)+rot.apply(annotation['source_local_position']);ori=rot*Rotation.from_quat(np.asarray(annotation['source_local_quaternion_wxyz'])[[1,2,3,0]]);quat=ori.as_quat()[[3,0,1,2]]
        assert unchanged(frozen,state(sim)),'Affordance sampler changed live state'
        record({'kind':'generic_handle_affordance_sample','resolved_body':body_name,'requested_entity':object_name,'annotation_sha256':hashlib.sha256(ANNOTATION.read_bytes()).hexdigest(),'physics_signature_sha256':annotation['physical_signature_sha256'],'position':pos.tolist(),'quaternion_wxyz':quat.tolist(),'live_qpos_qvel_ctrl_equality_time_unchanged':True,'source':'existing recorded handle sampler pose in object body frame','target_or_score_used':False})
        return pos,quat
    api_class.sample_grasp_pose=sample_grasp_pose
    changed=[key for key in set(before)|set(api_class.__dict__) if before.get(key) is not api_class.__dict__.get(key)]
    assert changed==['sample_grasp_pose'],changed
    assert old.__doc__==sample_grasp_pose.__doc__
    record({'kind':'generic_handle_affordance_install','only_class_attribute_changed':changed,'original_doc_preserved':True,'new_control_api_count':0,'scene_or_physics_modified':False})
    return old
