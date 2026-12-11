"""ESE rim rotation adapted to CaP-X's composable API.

Apache-2.0 upstream geometry/path code is retained under vendor/ese. The local
adapter uses public poses and boxes; full robot/world collision checking is
explicitly deferred. Target-box clearance is the only geometric preflight.
"""
import math
from types import SimpleNamespace
import mujoco
import numpy as np
from harness.composable import ComposableOperations
from harness.named_skills import rotation
from vendor.ese import tf
from vendor.ese.pour_direction import _pour_lean
from vendor.ese.tilt_path import tilt_path
from capx_kinematics_bridge import CapxKinematicsBridge
from capx_path_adapter import sample_verified_path
from capx_path_execution import execute_joint_samples,pose_residual

class TargetBoxClearance:
    def __init__(self,bridge,tcp,bounds,target_bounds,vertices_world=None):
        self.bridge=bridge;self.target=target_bounds;self.diagnostics=[]
        lo,hi=bounds
        corners=np.array([[x,y,z] for x in (lo[0],hi[0]) for y in (lo[1],hi[1]) for z in (lo[2],hi[2])])
        if vertices_world is not None:
            corners=np.asarray(vertices_world,dtype=float)
            if corners.shape!=(8,3) or not np.isfinite(corners).all():
                raise ValueError('Expected eight finite world-frame enclosure vertices')
        self.local=np.array([tf.rotate(tf.quat_conj(tcp[1]),x-tcp[0]) for x in corners])
    def __call__(self,path):
        self.diagnostics=[]
        if self.target is None:
            self.diagnostics.append({'scope':'no target specified; no target-box check'})
            return True
        a,b=self.target
        for k,q in enumerate(path):
            p,r=self.bridge.fk_tcp(q)
            corners=np.array([p+tf.rotate(r,x) for x in self.local])
            lo,hi=corners.min(0),corners.max(0)
            if np.all(hi>a) and np.all(b>lo):
                self.diagnostics.append({'waypoint':k,'reason':'predicted_object_target_box_overlap'})
                return False
        self.diagnostics.append({'scope':'sampled object/target boxes only','samples':len(path)})
        return True

class RobotSelfContacts:
    """Robot/gripper self-contact query on a scratch copy; live state is untouched."""
    def __init__(self,native):
        sim=native._env.handle.env.sim
        self.model=getattr(sim.model,'_model',sim.model)
        live=getattr(sim.data,'_data',sim.data)
        self.data=mujoco.MjData(self.model);self.data.qpos[:]=live.qpos
        names=[mujoco.mj_id2name(self.model,mujoco.mjtObj.mjOBJ_BODY,b) or '' for b in range(self.model.nbody)]
        self.robot={b for b,n in enumerate(names) if n.startswith(('robot0_','gripper0_'))}
        self.address=[int(self.model.jnt_qposadr[mujoco.mj_name2id(self.model,mujoco.mjtObj.mjOBJ_JOINT,f'robot0_joint{k}')])
                      for k in range(1,8)]
        self.baseline=self.pairs(np.asarray(live.qpos)[self.address])
    def pairs(self,arm):
        self.data.qpos[self.address]=arm
        mujoco.mj_forward(self.model,self.data)
        found=set()
        for c in self.data.contact[:self.data.ncon]:
            a,b=int(self.model.geom_bodyid[c.geom1]),int(self.model.geom_bodyid[c.geom2])
            if a in self.robot and b in self.robot and c.dist<-.002:found.add((min(a,b),max(a,b)))
        return found
    def colliding_waypoints(self,path):
        return [k for k,q in enumerate(path) if self.pairs(q)-self.baseline]

class ESEComposableOperations(ComposableOperations):
    TILT_SEGMENT_DEGREES=45.
    LEAN_LOOKAHEAD_DEGREES=90.
    STALL_DEGREES=5.

    def _planning_bridge(self):
        native=self.motion_native
        obs=self.api['get_observation']();arm=np.asarray(obs['robot_joint_pos'])[:7]
        fraction=float(obs['robot_joint_pos'][7])
        if not np.isfinite(fraction):
            raise ValueError('Nonfinite gripper state')
        bounded=float(np.clip(fraction,0.,1.))
        if bounded != fraction:
            self.record({'kind':'kinematic_finger_projection','observed_fraction':fraction,
                         'planning_fraction':bounded,'tolerance_fraction':0.001,
                         'simulation_state_unchanged':True})
        finger=float(native._robot.joints.lower_limits[7]+bounded*(native._robot.joints.upper_limits[7]-native._robot.joints.lower_limits[7]))
        return CapxKinematicsBridge(native._robot,native._pks,native._target_link_name,finger),arm

    def _lean_angle(self,obj,r0,axis):
        _,oq=self.api['get_object_pose'](obj)
        up=rotation(oq)@r0.T@np.array([0.,0.,1.])
        return math.atan2(float(np.dot(np.cross([0.,0.,1.],up),axis)),float(up[2]))

    def _select_lean(self,candidates,degrees,tcp,mouth,radius,over):
        """First candidate whose look-ahead tilt is reachable without arm self-contact."""
        sweep=math.radians(math.copysign(max(abs(degrees),self.LEAN_LOOKAHEAD_DEGREES),degrees))
        bridge,arm=self._planning_bridge();contacts=RobotSelfContacts(self.motion_native)
        report=[]
        for direction in candidates:
            p,q=tcp;pivot=mouth+direction*radius
            if over is not None:
                p=p+(over-pivot);pivot=over
            axis=np.cross([0.,0.,1.],direction)
            n=max(int(math.ceil(abs(sweep)/math.radians(10.))),1)
            poses=[(p,q)]
            for k in range(1,n+1):
                turn=tf.quat_axis_angle(axis,sweep*k/n)
                poses.append((pivot+tf.rotate(turn,p-pivot),tf.unit(tf.quat_mul(turn,q))))
            path,result=bridge.planner.solve_path(poses,arm)
            rows=bridge.planner.diagnostics
            worst=max((x['position_error_m'] for x in rows),default=0.)
            turned=max((x['orientation_error_degrees'] for x in rows),default=0.)
            colliding=contacts.colliding_waypoints(path) if result.ok else []
            ok=result.ok and worst<=.03 and turned<=3. and not colliding
            report.append({'direction_world':direction.tolist(),'feasible':ok,'plan':result.reason,
                           'max_position_error_m':worst,'max_orientation_error_degrees':turned,
                           'self_contact_waypoints':colliding})
            if ok:return direction,report
        return candidates[0],report

    def grasp(self,obj,part=None):
        if self.held is not None and self.held==obj:
            # Already holding obj: keep the grip. Programmes joined from independent requests repeat grasp.
            self.record({"kind":"grasp_already_held","object":obj})
            return {"held":True,"measured_lift_m":0.,"already_held":True}
        result=super().grasp(obj,self._resolve_part(obj,part))
        self._ese_sequences={}
        return result

    def _resolve_part(self,obj,part):
        """Accept a part given without its object prefix or _region suffix (part="handle")."""
        if part is None:
            return None
        names=set(self.list_objects())
        if part in names:
            return part
        stem=part[:-len("_region")] if part.endswith("_region") else part
        matches=[n for n in (f"{obj}_{stem}_region",f"{obj}_{stem}") if n in names]
        if matches:
            return matches[0]
        parts=sorted(n for n in names if n.startswith(obj+"_"))
        raise KeyError(f"Unknown part {part!r} of {obj!r}. Parts of {obj!r}: {parts or 'none (grasp it without part=)'}")

    def tilt(self,obj,degrees,target=None,mode="align_above"):
        """Rotate held obj around its estimated upper rim to an absolute angle.

        degrees: finite [-180,180] from its pre-grasp upright orientation.
        target: public object/region name or None. On first targeted call, align
        the estimated rim above target with vessel-height + 0.03m clearance;
        at most three public-pose alignment corrections. Rotation follows ESE
        10-degree planned waypoints. Zero returns upright without release.
        Returns measured TCP residual and target-box preflight diagnostics.
        mode="align_above" preserves the previous first-call rim alignment and
        leans over the rim opposite the grip.
        mode="in_place" preserves the current rim pivot without a preliminary
        translation; target selects horizontal lean direction only. It does
        not select a new height or contact point. A separate sequence is cached
        for each mode. Neither mode releases the object.
        The first aligning move rises vertically before moving horizontally.
        Changes above 45 degrees run as successive segments of at most 45
        degrees, each planned from the measured arm state; a segment that
        turns the vessel by less than 5 degrees ends the call (stalled=True).
        The lean direction is fixed on the first call: the preferred lean,
        else the approach bearing or a perpendicular lean, whichever first
        plans a look-ahead tilt (at least 90 degrees) without arm
        self-contact. An in_place call after an aligned call on the same
        target keeps that direction.
        Full arm/world collision checking is not enabled in this revision.
        """
        if mode not in ("align_above", "in_place"):
            raise ValueError("mode must be align_above or in_place")
        self._require_held(obj);self._check_held_following(obj)
        angle=float(degrees)
        if not math.isfinite(angle) or abs(angle)>180:raise ValueError('Invalid tilt angle')
        if target is not None and (not isinstance(target,str) or not target):raise ValueError('Invalid target')
        native=self.motion_native
        key=(obj,target) if mode == "align_above" else (obj,target,mode)
        if not hasattr(self,'_ese_sequences'):self._ese_sequences={}
        origin0,r0,lo0,hi0=self.initial_geometry[obj]
        mouth0=(lo0+hi0)/2;mouth0[2]=hi0[2]
        mouth_local=r0.T@(mouth0-origin0)
        radius=float(min((hi0-lo0)[:2])/2)
        if key not in self._ese_sequences:
            p,q=self._tcp();origin,oq=self.api['get_object_pose'](obj)
            mouth=np.asarray(origin)+rotation(oq)@mouth_local
            point=self._center(target) if target else mouth
            direction=point-mouth;direction[2]=0.
            separation=float(np.linalg.norm(direction))
            coincident=separation<=.012  # Existing public translation correction tolerance.
            # align_above moves the rim over the target before rotating, so the
            # pre-alignment approach bearing is incidental; lean opposite the grip.
            grip_lean=coincident or bool(target and mode == "align_above")
            bearing=direction/separation if separation>1e-9 else None
            if grip_lean:
                direction=_pour_lean(SimpleNamespace(scene={'robot':{'pos':[0.,0.,0.]}}),(p,q),mouth,point)
            direction/=np.linalg.norm(direction)
            over=None
            if target and mode == "align_above":
                _,top=self._bounds(target)
                over=self._center(target);over[2]=top[2]+float(hi0[2]-lo0[2])+.03
            # An in-place call continues the pour of an earlier aligned call on
            # the same target in its direction.
            inherited=(mode == "in_place" and target is not None
                       and (obj,target) in self._ese_sequences)
            lookahead=[]
            if inherited:
                direction=self._ese_sequences[(obj,target)]['direction'].copy()
            elif angle != 0.:
                # Preferred lean first, then the approach bearing and the two
                # perpendicular leans; keep the first whose look-ahead tilt is
                # reachable without arm self-contact.
                candidates=[direction]
                if bearing is not None and not coincident and float(bearing@direction)<.99:
                    candidates.append(bearing)
                side=np.array([-direction[1],direction[0],0.])
                candidates+= [side,-side]
                direction,lookahead=self._select_lean(candidates,angle,(p,q),mouth,radius,over)
            self.record({'kind':'ese_tilt_direction','object':obj,'target':target,
                         'horizontal_separation_m':separation,'coincident_threshold_m':.012,
                         'used_ese_grip_direction':grip_lean,'inherited_aligned_direction':inherited,
                         'lean_lookahead':lookahead,'direction_world':direction.tolist()})
            self._ese_sequences[key]={'direction':direction}
            if over is not None:
                # Rise first so the horizontal approach does not sweep the
                # vessel through the target or its support.
                p,q=self._tcp();origin,oq=self.api['get_object_pose'](obj)
                rise=float(over[2]-(np.asarray(origin)+rotation(oq)@mouth_local)[2])
                if rise>.005:
                    self.api['goto_pose'](p+np.array([0.,0.,rise]),q)
                    self._check_held_following(obj)
                for _ in range(3):
                    p,q=self._tcp();origin,oq=self.api['get_object_pose'](obj)
                    mouth=np.asarray(origin)+rotation(oq)@mouth_local
                    shift=over-(mouth+direction*radius)
                    if np.linalg.norm(shift)<.004:break
                    self.api['goto_pose'](p+shift,q)
                    self._check_held_following(obj)
        direction=self._ese_sequences[key]['direction'];axis=np.cross([0.,0.,1.],direction)
        p,q=self._tcp();origin,oq=self.api['get_object_pose'](obj)
        mouth=np.asarray(origin)+rotation(oq)@mouth_local
        # ESE selects one world-space rim pivot for the complete tilt/return.
        # Keep it across absolute-angle calls; recomputing mouth + world lean
        # after rotation selects a different material point on the vessel.
        sequence=self._ese_sequences[key]
        if 'pivot_world_m' not in sequence:
            sequence['pivot_world_m']=(mouth+direction*radius).copy()
        pivot=sequence['pivot_world_m'].copy()
        now=self._lean_angle(obj,r0,axis)
        span=math.radians(angle)-now;limit=math.radians(self.TILT_SEGMENT_DEGREES)
        if abs(span)>limit+1e-6:
            step=math.degrees(now+math.copysign(limit,span))
            self.record({'kind':'tilt_segment','object':obj,'from_degrees':math.degrees(now),
                         'segment_to_degrees':step,'requested_degrees':angle})
            partial=self.tilt(obj,step,target,mode)
            progress=math.degrees(abs(self._lean_angle(obj,r0,axis)-now))
            if progress<self.STALL_DEGREES:
                # Repeating a segment that did not move the vessel only twists
                # it in the grasp; report the measured stall instead.
                self.record({'kind':'tilt_segment_stalled','object':obj,'progress_degrees':progress,
                             'requested_degrees':angle})
                return {**partial,'stalled':True}
            return self.tilt(obj,angle,target,mode)
        bridge,arm=self._planning_bridge()
        # Track the initial public enclosure with the rigid object. Rotating
        # a fresh world AABB repeatedly inflates empty space at tilted poses.
        initial_corners=np.array([[x,y,z] for x in (lo0[0],hi0[0])
                                  for y in (lo0[1],hi0[1]) for z in (lo0[2],hi0[2])])
        object_local=(initial_corners-origin0)@r0
        enclosure_world=object_local@rotation(oq).T+np.asarray(origin)
        check=TargetBoxClearance(bridge,(p,q),self._bounds(obj),self._bounds(target) if target else None,
                                 vertices_world=enclosure_world)
        bridge.planner.collision_check=check
        path,result,count=tilt_path(SimpleNamespace(ik=bridge),arm,(p,q),math.radians(angle)-now,axis,pivot)
        planning_residuals = {
            'max_position_error_m': max((x['position_error_m'] for x in bridge.planner.diagnostics), default=0.),
            'max_orientation_error_degrees': max((x['orientation_error_degrees'] for x in bridge.planner.diagnostics), default=0.),
            'max_joint_limit_excess_rad': max((x['joint_limit_excess_rad'] for x in bridge.planner.diagnostics), default=0.),
            'diagnostic_only': True,
        }
        self.record({'kind':'ese_tilt_plan','object':obj,'angle':angle,'waypoints':count,'plan':result.__dict__, 'planning_residuals':planning_residuals, 'ik_waypoint_diagnostics':bridge.planner.diagnostics,
                     'clearance_scope':'object/target boxes only','clearance':check.diagnostics,'pivot_m':pivot.tolist()})
        if not result.ok:raise RuntimeError('Tilt preflight: '+result.reason)
        remaining=int(native._env.max_steps-native._env.handle._n_steps)
        velocities=np.minimum(np.asarray(native._robot.joints.velocity_limits)[:7],1.)
        samples,_=sample_verified_path(arm,path,result,velocities,3.*np.ones(7),.05,max(abs(math.degrees(math.radians(angle)-now))/60.,.1),remaining-100)
        overlap_clear=check(np.vstack([arm,samples]))
        self.record({'kind':'interpolated_clearance_diagnostic','clear':overlap_clear,'details':check.diagnostics,'diagnostic_only':True})
        joint_path=np.vstack([arm,path])
        requested_duration=max(abs(math.degrees(math.radians(angle)-now))/60.,.1)
        self.record({'kind':'tilt_timing_diagnostic','angle_degrees':angle,
                     'joint_path_rad':joint_path.tolist(),
                     'max_joint_waypoint_delta_rad':float(np.max(np.abs(np.diff(joint_path,axis=0)))),
                     'requested_duration_s':requested_duration,'sampled_duration_s':len(samples)*.05,
                     'time_stretch_ratio':len(samples)*.05/requested_duration,
                     'control_samples':len(samples),'angular_spacing_degrees':10.,'timing_method':'upstream_ESE_joint_move_per_segment'})
        sample_velocity=np.diff(np.vstack([arm,samples]),axis=0)/.05
        self.record({'kind':'sample_velocity_diagnostic','max_abs_rad_s':float(np.max(np.abs(sample_velocity)))})
        desired=bridge.fk_tcp(path[-1])
        last_waypoint = bridge.planner.diagnostics[-1]
        requested_tcp = (last_waypoint['requested_position_m'],
                         last_waypoint['requested_quaternion_wxyz'])
        diagnostic=execute_joint_samples(native._env,samples,result,desired,self._tcp,remaining,self.record,settle_ticks=25,requested_tcp=requested_tcp)
        self._check_held_following(obj)
        return {**diagnostic,'planning_residuals':planning_residuals,'target_box_clear':overlap_clear,'clearance_scope':'object/target boxes only','waypoints':count,'pivot_world_m':pivot.tolist()}
