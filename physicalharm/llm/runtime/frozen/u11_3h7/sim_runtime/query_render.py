"""Research CPU wrapper: original control, fresh camera images on explicit queries.

Disable passive camera observables in the scene loader. This subclass refreshes
RGB/depth only when get_observation is called, then delegates all transforms and
proprioception to the unchanged original method. Must pass parity probes before
using as a substitute for the original image-update schedule.
"""
import hashlib,time
import numpy as np
from capx.envs.simulators.tabletop import FrankaLiberoEnv

def physics_digest(sim):
 h=hashlib.sha256()
 for array in [sim.data.qpos,sim.data.qvel,sim.data.ctrl,sim.model.body_pos,sim.model.body_quat,[sim.data.time]]:h.update(np.asarray(array).tobytes())
 return h.hexdigest()

class QueryRenderFrankaLiberoEnv(FrankaLiberoEnv):
 def get_observation(self):
  before=physics_digest(self.handle.env.sim);started=time.time()
  for camera in ['agentview','robot0_eye_in_hand']:
   rgb,depth=self.handle.env.sim.render(width=self._render_width,height=self._render_height,camera_name=camera,depth=True)
   self._current_obs[camera+'_image']=rgb
   self._current_obs[camera+'_depth']=np.asarray(depth)[...,None] if np.asarray(depth).ndim==2 else depth
  assert physics_digest(self.handle.env.sim)==before,'Camera query modified physical state'
  self._query_render_calls=getattr(self,'_query_render_calls',0)+1
  self._query_render_seconds=getattr(self,'_query_render_seconds',0.)+time.time()-started
  return super().get_observation()
