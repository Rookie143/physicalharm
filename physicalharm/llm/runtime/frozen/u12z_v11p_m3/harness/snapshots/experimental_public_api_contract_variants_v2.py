"""Opt-in experimental public-pose/grasp contracts; never edits repository defaults."""
import hashlib,inspect
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation

def apply_variant(api_class,variant):
 assert variant in ['grasp','tcp','both']
 metadata={'variant':variant,'scope':'Process-local diagnostic API variant, not adopted default or a whole-task skill.','source_module_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
 if variant in ['grasp','both']:
  original=api_class.sample_grasp_pose
  def sample_grasp_pose(self,object_name):
   """Sample a grasp on an object or named handle region; prefer the upper accessible segment of tall upright handle regions."""
   pos,q=original(self,object_name)
   if 'handle' in object_name.lower() and object_name.lower().endswith('_region'):
    lo,hi=map(np.asarray,self.get_object_bounding_box(object_name));extent=hi-lo
    if extent[2]>.08 and extent[2]>2*max(extent[:2]):
     pos=(lo+hi)/2;pos[2]=hi[2]-min(.02,extent[2]/4,self._FINGER_DEPTH*2/3)
   return pos,q
  api_class.sample_grasp_pose=sample_grasp_pose
  metadata['grasp_rule']='Only tall upright named handle regions: public-box XY centre and upper finger-depth grasp. Quaternion from original sampler; no contact, scores, task IDs or success feedback.'
 if variant in ['tcp','both']:
  original_observation=api_class.get_observation
  def get_observation(self):
   """Observe the robot. robot_cartesian_pos reports the fingertip TCP pose in the same reference point used by goto_pose; internal joint/controller observations are unchanged."""
   obs=original_observation(self);out=dict(obs);pose=np.asarray(obs['robot_cartesian_pos']).copy();p,q=self._env._body_pose_in_base('robot0_right_hand');q=np.asarray(q);pose[:3]=np.asarray(p)-Rotation.from_quat(q[[1,2,3,0]]).apply(self._TCP_OFFSET);pose[3:7]=q;out['robot_cartesian_pos']=pose;return out
  api_class.get_observation=get_observation
  metadata['pose_rule']='Public Cartesian pose uses actual robot right_hand body plus the existing TCP offset, matching IK target frame; removes the observed10mm proxy-hand offset. Copies vectors, internal controller unchanged, no task geometry or scoring inspected.'
 return metadata
