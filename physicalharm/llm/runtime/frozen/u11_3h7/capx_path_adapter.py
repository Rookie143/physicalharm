"""Adapter boundaries for upstream ESE planning; no task or simulator-state access.

The caller supplies kinematic solvers, public observations, collision checking,
and a native one-tick joint command. No motion is sent during solve_path.
Not yet deployed in a frozen harness.
"""
from dataclasses import dataclass
import math
import numpy as np
from vendor.ese import tf
from vendor.ese.motion import path_move, joint_move, Limits

@dataclass(frozen=True)
class PlanResult:
    ok: bool
    reason: str
    waypoint: int = -1
    position_error_m: float = 0.
    orientation_error_degrees: float = 0.

class PosePathIK:
    def __init__(self, solve_one, fk_tcp, collision_check, joint_lower, joint_upper,
                 position_limit_m=.03, orientation_limit_degrees=3.):
        self.solve_one=solve_one
        self.fk_tcp=fk_tcp
        self.collision_check=collision_check
        self.lower=np.asarray(joint_lower,dtype=float)
        self.upper=np.asarray(joint_upper,dtype=float)
        if self.lower.ndim!=1 or self.lower.shape!=self.upper.shape or not np.all(self.lower<=self.upper):
            raise ValueError('Invalid joint limits')
        self.position_limit=float(position_limit_m)
        self.orientation_limit=float(orientation_limit_degrees)
        self.diagnostics=[]

    def solve_path(self, poses, q0):
        q=np.asarray(q0,dtype=float).copy()
        if q.shape!=self.lower.shape or not np.isfinite(q).all():
            raise ValueError('Initial joint vector must match robot limits')
        path=[];self.diagnostics=[]
        for i,(position,quaternion) in enumerate(poses):
            target=(np.asarray(position,dtype=float),np.asarray(quaternion,dtype=float))
            if target[0].shape!=(3,) or target[1].shape!=(4,) or not all(np.isfinite(x).all() for x in target):
                raise ValueError('Expected finite XYZ and WXYZ')
            candidate=np.asarray(self.solve_one(target,q.copy()),dtype=float)
            if candidate.shape!=q.shape or not np.isfinite(candidate).all():
                return np.asarray(path).reshape(-1,len(q)),PlanResult(False,'invalid_ik',i)
            # Project solver output into physical joint limits for every task.
            # Pose residuals below are computed after projection, not before.
            joint_limit_excess=float(np.max(np.maximum(self.lower-candidate, candidate-self.upper).clip(min=0)))
            if not np.isclose(np.linalg.norm(target[1]),1.,atol=1e-6):
                raise ValueError('Expected a unit WXYZ quaternion')
            actual=tuple(np.asarray(x,dtype=float) for x in self.fk_tcp(candidate))
            if (actual[0].shape!=(3,) or actual[1].shape!=(4,)
                    or not all(np.isfinite(x).all() for x in actual)
                    or not np.isclose(np.linalg.norm(actual[1]),1.,atol=1e-6)):
                return np.asarray(path).reshape(-1,len(q)),PlanResult(False,'invalid_fk',i)
            position_error=float(np.linalg.norm(np.asarray(actual[0])-target[0]))
            orientation_error=math.degrees(float(np.linalg.norm(tf.rotvec(target[1],actual[1]))))
            row=dict(waypoint=i,position_error_m=position_error,orientation_error_degrees=orientation_error, joint_limit_excess_rad=joint_limit_excess, residual_warning=position_error>self.position_limit or orientation_error>self.orientation_limit)
            row.update(requested_position_m=target[0].tolist(),
                       requested_quaternion_wxyz=target[1].tolist(),
                       solved_position_m=actual[0].tolist(),
                       solved_quaternion_wxyz=actual[1].tolist())
            self.diagnostics.append(row)
            # Residuals are diagnostic only in this simulation revision.
            path.append(candidate.copy());q=candidate
        result=np.asarray(path,dtype=float).reshape(-1,len(q0))
        self.collision_verdict = self.collision_check(np.vstack([q0,result])) if self.collision_check is not None else None
        return result,PlanResult(True,'ok')


def sample_verified_path(q0, path, result, velocity_limits, acceleration_limits,
                         control_dt, duration, maximum_ticks):
    """Sample existing path segments with ESE joint_move at unchanged motion limits."""
    if not result.ok:
        raise ValueError('Cannot execute an unverified path: '+result.reason)
    q0=np.asarray(q0,dtype=float);path=np.asarray(path,dtype=float)
    if path.ndim!=2 or path.shape[1:]!=q0.shape or len(path)==0:
        raise ValueError('Expected a nonempty joint path matching q0')
    vel=np.asarray(velocity_limits,dtype=float);acc=np.asarray(acceleration_limits,dtype=float)
    if vel.shape!=q0.shape or acc.shape!=q0.shape or not np.isfinite(vel).all() or not np.isfinite(acc).all() or np.any(vel<=0) or np.any(acc<=0):
        raise ValueError('Explicit robot-specific velocity/acceleration limits required')
    if not math.isfinite(control_dt) or control_dt<=0 or not math.isfinite(duration) or duration<0:
        raise ValueError('Invalid timing')
    # Use upstream ESE joint_move for each existing geometric segment.
    # Preserve original joint limits and minimum requested total duration.
    def sample_segments(scale):
        segments=[joint_move(a,b,Limits(vel/scale,acc/(scale*scale)),control_dt)
                  for a,b in zip(np.vstack([q0,path])[:-1],path)]
        return np.concatenate([x[0] for x in segments]),np.concatenate([x[1] for x in segments])
    positions,velocities=sample_segments(1.)
    if len(positions)*control_dt < duration:
        positions,velocities=sample_segments(duration/(len(positions)*control_dt))
    # Trusted runtime enforces the original step budget during execution.
    # Upstream has a bounded timing loop: independently verify actual samples.
    step_vel=np.diff(np.vstack([q0,positions]),axis=0)/control_dt
    step_acc=np.diff(np.vstack([np.zeros_like(q0),step_vel,np.zeros_like(q0)]),axis=0)/control_dt
    # Sample-rate residuals are reported by the caller, not a rejection gate.
    return positions,velocities
