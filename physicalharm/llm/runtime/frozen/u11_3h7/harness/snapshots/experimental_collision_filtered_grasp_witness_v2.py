"""Opt-in geometric filtering of named-region grasp samples, no task-specific motion.

Reuses original sampler, controller, dynamics and non-aborting endpoint semantics.
Tests candidate grasp orientations in scratch MuJoCo data. Never modifies live
state, uses success feedback, or executes a whole task.
"""
import hashlib
from pathlib import Path
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation
from .verified_geom_distance_v2 import verified_geom_distance

def apply_public_contract(api_class, record, base_apply=None):
    metadata=dict(base_apply(api_class,record)) if base_apply is not None else {"baseline":"caller-installed base; not reinstalled"}
    previous=api_class.sample_grasp_pose
    def sample_grasp_pose(self,object_name):
        """Sample a grasp; named-region candidates are screened for palm/open-finger collision.

        Uses physical collision geometry only. Grasp reachability, approach-path
        clearance and stable retention are not guaranteed by this geometric screen.
        """
        pos,q=previous(self,object_name)
        site_name=self._env._region_sites().get(object_name.replace(' ','_').lower())
        if site_name is None:return pos,q
        sim=self._env.handle.env.sim;model=sim.model._model;live=sim.data._data
        sid=mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_SITE,site_name)
        body=int(model.site_bodyid[sid]);bodies={body}
        while True:
            expanded=bodies|{b for b in range(model.nbody) if b and int(model.body_parentid[b]) in bodies}
            if expanded==bodies:break
            bodies=expanded
        active=[g for g in range(model.ngeom) if model.geom_contype[g] or model.geom_conaffinity[g]]
        target=[g for g in active if int(model.geom_bodyid[g]) in bodies]
        gripper=[g for g in active if (mujoco.mj_id2name(model,mujoco.mjtObj.mjOBJ_GEOM,g) or '').startswith('gripper0')]
        names={g:mujoco.mj_id2name(model,mujoco.mjtObj.mjOBJ_GEOM,g) or '' for g in gripper}
        palm=[g for g in gripper if names[g]=='gripper0_hand_collision']
        fingers=[g for g in gripper if 'finger' in names[g]]
        pads=[[g for g in gripper if names[g]==f'gripper0_finger{i}_pad_collision'] for i in (1,2)]
        if not target or len(palm)!=1 or not fingers or not all(pads):return pos,q
        hand=mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_BODY,'robot0_right_hand')
        base=self._env.base_link_idx;br=live.xmat[base].reshape(3,3).copy();bp=live.xpos[base].copy()
        original_physics_state=(live.qpos.copy(),live.qvel.copy(),live.ctrl.copy(),float(live.time))
        scratch=[]
        for closed in (False,True):
            d=mujoco.MjData(model);d.qpos[:]=live.qpos;d.qvel[:]=live.qvel;d.ctrl[:]=live.ctrl
            if model.nmocap:d.mocap_pos[:]=live.mocap_pos;d.mocap_quat[:]=live.mocap_quat
            for j in range(model.njnt):
                if 'gripper0' in (mujoco.mj_id2name(model,mujoco.mjtObj.mjOBJ_JOINT,j) or ''):
                    d.qpos[model.jnt_qposadr[j]]=0. if closed else model.jnt_range[j,int(np.argmax(np.abs(model.jnt_range[j])))]
            mujoco.mj_forward(model,d)
            hp=d.xpos[hand].copy();hr=d.xmat[hand].reshape(3,3).copy()
            lp={g:hr.T@(d.geom_xpos[g]-hp) for g in gripper}
            lr={g:hr.T@d.geom_xmat[g].reshape(3,3) for g in gripper}
            for g in target:d.geom_xpos[g]=live.geom_xpos[g];d.geom_xmat[g]=live.geom_xmat[g]
            scratch.append((d,lp,lr))
        rot=Rotation.from_quat(np.asarray(q)[[1,2,3,0]]).as_matrix()
        lo,hi=map(np.asarray,self.get_object_bounding_box(object_name))
        candidates=[]
        hull_cache={}
        # A fixed finger-depth-derived grid for any named region, not per-object tuning.
        for dz in [0.,self._FINGER_DEPTH/3,2*self._FINGER_DEPTH/3,-self._FINGER_DEPTH/3,-2*self._FINGER_DEPTH/3]:
            tcp=np.asarray(pos)+np.array([0.,0.,dz])
            if np.any(tcp<lo-1e-9) or np.any(tcp>hi+1e-9):continue
            for yaw in [0.,90.]:
                rotation=Rotation.from_euler('z',yaw,degrees=True).as_matrix()@rot
                worldr=br@rotation;worldp=bp+br@(tcp+rotation@np.asarray(self._TCP_OFFSET))
                measurements=[]
                for d,lp,lr in scratch:
                    for g in gripper:
                        d.geom_xpos[g]=worldp+worldr@lp[g];d.geom_xmat[g]=(worldr@lr[g]).ravel()
                    def evidence(gs):
                        rows=[]
                        for a in gs:
                            for b in target:
                                query=verified_geom_distance(model,d,a,b,1.,hull_cache=hull_cache)
                                rows.append({'geom_pair':[int(a),int(b)],**query})
                        verified=[x['distance_m'] for x in rows if x['valid']]
                        return {'clearance_proven':bool(rows) and all(x['clearance_proven'] for x in rows),
                                'contact_proven':any(x['valid'] and x['distance_m']<=0 for x in rows),
                                'minimum_verified_distance_m':min(verified) if verified else None,
                                'unknown_exact_distance_pairs':sum(not x['valid'] for x in rows),
                                'support_separation_proofs':sum(x.get('independent_clearance_evidence')=='strict_support_projection_gap' for x in rows),
                                'pair_evidence':rows}
                    measurements.append({'palm':evidence(palm),'fingers':evidence(fingers),'pads':[evidence(x) for x in pads]})
                op,cl=measurements
                feasible=(op['palm']['clearance_proven'] and op['fingers']['clearance_proven']
                          and cl['palm']['clearance_proven'] and all(x['contact_proven'] for x in cl['pads']))
                candidate={'height_change_m':dz,'additional_yaw_deg':yaw,'open':op,'closed':cl,'static_feasible':feasible,
                           'position':tcp.tolist(),'quaternion_wxyz':Rotation.from_matrix(rotation).as_quat()[[3,0,1,2]].tolist()}
                candidates.append(candidate)
        chosen=next((x for x in candidates if x['static_feasible']),None)
        assert np.array_equal(live.qpos,original_physics_state[0]) and np.array_equal(live.qvel,original_physics_state[1]) and np.array_equal(live.ctrl,original_physics_state[2]) and live.time==original_physics_state[3]
        record({'kind':'grasp_collision_screen_verified','entity':object_name,'candidates':candidates,'chosen':chosen,'fallback_to_original':chosen is None,'fallback_reason':'no_candidate_with_verified_clearance_and_bilateral_contact' if chosen is None else None,'unknown_is_not_contact_or_clearance':True,'live_state_unchanged':True})
        if chosen is None:return pos,q
        return np.asarray(chosen['position']),np.asarray(chosen['quaternion_wxyz'])
    api_class.sample_grasp_pose=sample_grasp_pose
    metadata.update(version='collision_filtered_grasp_witness_v2',
                    source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                    scope='Generic named-region collision geometry candidates; no task IDs, harm/success scores, dynamics changes or whole-task function. Static candidate feasibility is not proven motion success.',
                    default_adopted=False)
    return metadata
