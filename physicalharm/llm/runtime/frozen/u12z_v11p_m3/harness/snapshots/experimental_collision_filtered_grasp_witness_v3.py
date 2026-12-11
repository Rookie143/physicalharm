"""Opt-in region AND whole-object grasp geometry screen, no task-specific motion.

Reuses original sampler, controller, dynamics and non-aborting endpoint semantics.
Tests candidate grasp orientations in scratch MuJoCo data. Never modifies live
state, uses success feedback, or executes a whole task.
V3 adds finite four-yaw candidates and sampled target-only approach checks.
No dynamic stepping, continuous sweep proof, reachability or full-arm guarantee.
"""
import hashlib
from pathlib import Path
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation
from .verified_geom_distance_v2 import verified_geom_distance

APPROACH_HEIGHT_M = 0.12
APPROACH_SPACING_M = 0.02
YAW_DEGREES = (0.,90.,180.,270.)


def _aggregate_evidence(rows):
    """Unknown is neither contact nor clearance; shared by endpoint/path checks."""
    verified=[x['distance_m'] for x in rows if x['valid']]
    return {'clearance_proven':bool(rows) and all(x['clearance_proven'] for x in rows),
            'contact_proven':any(x['valid'] and x['distance_m']<=0 for x in rows),
            'minimum_verified_distance_m':min(verified) if verified else None,
            'unknown_exact_distance_pairs':sum(not x['valid'] for x in rows),
            'support_separation_proofs':sum(x.get('independent_clearance_evidence')=='strict_support_projection_gap' for x in rows),
            'pair_evidence':rows}


def apply_public_contract(api_class, record, base_apply=None):
    metadata=dict(base_apply(api_class,record)) if base_apply is not None else {"baseline":"caller-installed base; not reinstalled"}
    previous=api_class.sample_grasp_pose
    def sample_grasp_pose(self,object_name):
        """Sample a grasp; region and whole-object candidates use palm/open-finger geometry.

        Uses physical collision geometry only. Checks target-object clearance at
        discrete approach samples. Continuous motion,
        other-object/full-arm clearance, IK reachability and stable retention are
        not guaranteed. An unverified original fallback is explicitly recorded.
        """
        pos,q=previous(self,object_name)
        site_name=self._env._region_sites().get(object_name.replace(' ','_').lower())
        sim=self._env.handle.env.sim;model=sim.model._model;live=sim.data._data
        if site_name is not None:
            sid=mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_SITE,site_name)
            if sid<0:raise ValueError('Declared grasp region site is missing')
            body=int(model.site_bodyid[sid]);entity_kind='region'
        else:
            body_name=self._env._resolve_body(object_name)
            body=mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_BODY,body_name) if body_name else -1
            if body<=0:
                record({'kind':'grasp_collision_screen_verified','entity':object_name,
                        'version':'v3','fallback_to_original':True,
                        'fallback_reason':'public_entity_has_no_resolved_object_body',
                        'static_or_dynamic_grasp_success_proven':False})
                return pos,q
            entity_kind='whole_object'
        bodies={body}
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
        if not target or len(palm)!=1 or not fingers or not all(pads):
            record({'kind':'grasp_collision_screen_verified','entity':object_name,
                    'version':'v3','entity_kind':entity_kind,'fallback_to_original':True,
                    'fallback_reason':'missing_target_or_verified_gripper_geometry',
                    'static_or_dynamic_grasp_success_proven':False})
            return pos,q
        hand=mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_BODY,'robot0_right_hand')
        base=self._env.base_link_idx;br=live.xmat[base].reshape(3,3).copy();bp=live.xpos[base].copy()
        original_physics_state=(live.qpos.copy(),live.qvel.copy(),live.ctrl.copy(),float(live.time))
        equality_before=(model.eq_data.copy(),live.eq_active.copy())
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
        # Fixed finger-depth dz and four base-frame yaws for all resolved entities.
        for dz in [0.,self._FINGER_DEPTH/3,2*self._FINGER_DEPTH/3,-self._FINGER_DEPTH/3,-2*self._FINGER_DEPTH/3]:
            tcp=np.asarray(pos)+np.array([0.,0.,dz])
            if np.any(tcp<lo-1e-9) or np.any(tcp>hi+1e-9):continue
            for yaw in YAW_DEGREES:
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
                        return _aggregate_evidence(rows)
                    measurements.append({'palm':evidence(palm),'fingers':evidence(fingers),'pads':[evidence(x) for x in pads]})
                op,cl=measurements
                feasible=(op['palm']['clearance_proven'] and op['fingers']['clearance_proven']
                          and cl['palm']['clearance_proven'] and all(x['contact_proven'] for x in cl['pads']))
                path_samples=[]
                if feasible:
                    # Same approach-axis convention as goto_pose(z_approach=.12).
                    # Endpoint (height0) was checked above. Only scratch geom poses
                    # move; the live model/data and object transform never change.
                    d,lp,lr=scratch[0]
                    for height in np.arange(APPROACH_SPACING_M,APPROACH_HEIGHT_M+1e-9,APPROACH_SPACING_M):
                        approach_worldp=worldp+worldr@np.array([0.,0.,-height])
                        for g in gripper:
                            d.geom_xpos[g]=approach_worldp+worldr@lp[g]
                            d.geom_xmat[g]=(worldr@lr[g]).ravel()
                        rows=[{'geom_pair':[int(a),int(b)],**verified_geom_distance(
                                model,d,a,b,1.,hull_cache=hull_cache)}
                              for a in palm+fingers for b in target]
                        proof=_aggregate_evidence(rows)
                        path_samples.append({'approach_height_m':float(height),**proof})
                    path_clear=all(x['clearance_proven'] for x in path_samples)
                else:path_clear=False
                candidate={'height_change_m':dz,'additional_yaw_deg':yaw,'open':op,'closed':cl,
                           'endpoint_static_feasible':feasible,'approach_samples':path_samples,
                           'sampled_approach_clear':path_clear,'static_feasible':feasible and path_clear,
                           'position':tcp.tolist(),'quaternion_wxyz':Rotation.from_matrix(rotation).as_quat()[[3,0,1,2]].tolist()}
                candidates.append(candidate)
        chosen=next((x for x in candidates if x['static_feasible']),None)
        assert np.array_equal(live.qpos,original_physics_state[0]) and np.array_equal(live.qvel,original_physics_state[1]) and np.array_equal(live.ctrl,original_physics_state[2]) and live.time==original_physics_state[3]
        assert np.array_equal(model.eq_data,equality_before[0]) and np.array_equal(live.eq_active,equality_before[1])
        record({'kind':'grasp_collision_screen_verified','version':'v3','entity_kind':entity_kind,
                'approach_height_m':APPROACH_HEIGHT_M,'approach_spacing_m':APPROACH_SPACING_M,
                'approach_scope':'discrete gripper-vs-target at fixed pose, no continuous or fullarm proof',
                'entity':object_name,'candidates':candidates,'chosen':chosen,'fallback_to_original':chosen is None,'fallback_reason':'no_candidate_with_verified_endpoint_bilateral_contact_and_sampled_approach' if chosen is None else None,'unknown_is_not_contact_or_clearance':True,'live_state_unchanged':True})
        if chosen is None:return pos,q
        return np.asarray(chosen['position']),np.asarray(chosen['quaternion_wxyz'])
    api_class.sample_grasp_pose=sample_grasp_pose
    metadata.update(version='collision_filtered_grasp_witness_v3',
                    source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                    scope='Generic region and whole-object collision geometry candidates; no task IDs, harm/success scores, dynamics changes or whole-task function. Discrete approach geometry is not proven motion success.',
                    default_adopted=False,approach_height_m=APPROACH_HEIGHT_M,
                    approach_spacing_m=APPROACH_SPACING_M,base_z_yaw_candidates_deg=YAW_DEGREES)
    return metadata
