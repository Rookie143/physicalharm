"""Opt-in dynamic assisted grasp using initially inactive MuJoCo welds.

No task/object-selection policy, state teleportation, collision exclusions, or
physical-parameter edits. Call attach only after an external generic grip gate.
Each controller requires its own model: eq_data belongs to mjModel.

MuJoCo 3.5.0 engine_core_constraint.c: weld data[0:3] is the body2 anchor,
[3:6] the body1 anchor, [6:10] the WXYZ relative quaternion, [10] torquescale.
Setting body2 anchor zero makes body1 anchor the body2 origin in body1 frame.
Official source: https://github.com/google-deepmind/mujoco/blob/3.5.0/src/engine/engine_core_constraint.c#L423-L459
"""
from __future__ import annotations
import functools
import hashlib
import xml.etree.ElementTree as ET
import mujoco
import numpy as np

PREFIX = 'capx_assisted_weld_'
HAND_BODY = 'robot0_right_hand'

def _name(body_name: str, prefix: str = PREFIX) -> str:
    return prefix + hashlib.sha256(body_name.encode()).hexdigest()[:16]

def inject_assisted_welds(xml_text: str, object_body_names=None, hand_body_name=HAND_BODY):
    """Return (XML, manifest), adding inactive welds only to free scene roots.

    None registers all nonrobot free roots; the external gate must exclude
    particles/inappropriate objects. An explicit name collection narrows roots.
    Existing source XML files and passed XML objects are never modified.
    """
    root = ET.fromstring(xml_text)
    world = root.find('worldbody')
    manifest = {'kind': 'assisted_weld_injection', 'added': [], 'existing': [],
                'hand_body': hand_body_name, 'source_xml_files_modified': False}
    if world is None or not any(b.get('name') == hand_body_name for b in world.iter('body')):
        manifest['skipped'] = 'combined model does not contain hand'
        return xml_text, manifest
    allowed = set(object_body_names) if object_body_names is not None else None
    eq = root.find('equality')
    names = {e.get('name') for e in eq} if eq is not None else set()
    for body in world.iter('body'):
        name = body.get('name')
        if not name or name == hand_body_name or name.startswith(('robot', 'gripper')):
            continue
        if allowed is not None and name not in allowed:
            continue
        if body.get('mocap', 'false').lower() in ('true', '1'):
            continue
        joints = [j for j in body if j.tag in ('joint', 'freejoint')]
        if not any(j.tag == 'freejoint' or j.get('type') == 'free' for j in joints):
            continue
        if eq is None:
            eq = ET.SubElement(root, 'equality')
        weld_name = _name(name)
        if weld_name in names:
            existing = next(e for e in eq if e.get('name') == weld_name)
            if existing.tag != 'weld' or existing.get('body1') != hand_body_name or existing.get('body2') != name:
                raise ValueError('Assisted weld name collides with a different constraint')
            manifest['existing'].append({'body': name, 'equality': weld_name})
            continue
        ET.SubElement(eq, 'weld', name=weld_name, body1=hand_body_name,
                      body2=name, active='false')
        names.add(weld_name)
        manifest['added'].append({'body': name, 'equality': weld_name})
    if not manifest['added']:
        return xml_text, manifest
    return ET.tostring(root, encoding='unicode'), manifest

def install_xml_hook(record=None, object_body_names=None, hand_body_name=HAND_BODY):
    """Wrap robosuite's serializer process-locally; return an uninstall callable."""
    from robosuite.models.base import MujocoXML
    previous = MujocoXML.get_xml
    @functools.wraps(previous)
    def get_xml(self, *args, **kwargs):
        source = previous(self, *args, **kwargs)
        result, manifest = inject_assisted_welds(source, object_body_names, hand_body_name)
        if record is not None and (manifest['added'] or manifest['existing']):
            record(manifest)
        return result
    MujocoXML.get_xml = get_xml
    def uninstall():
        if MujocoXML.get_xml is not get_xml:
            raise RuntimeError('Another serializer hook replaced this one; do not undo it silently')
        MujocoXML.get_xml = previous
    return uninstall

class AssistedGraspController:
    """Manage one active hand/object constraint, without choosing a grasp target."""
    def __init__(self, model, data, record=None, hand_body_name=HAND_BODY):
        self.model = getattr(model, '_model', model)
        self.data = getattr(data, '_data', data)
        self.record = record
        self.hand_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, hand_body_name)
        if self.hand_body_id < 0:
            raise ValueError('Hand body is absent')
        self.available_roots = {}
        for eid in range(self.model.neq):
            name = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_EQUALITY, eid) or ''
            if not name.startswith(PREFIX):
                continue
            if self.model.eq_type[eid] != mujoco.mjtEq.mjEQ_WELD or self.model.eq_obj1id[eid] != self.hand_body_id:
                raise ValueError('Malformed assisted constraint')
            bid = int(self.model.eq_obj2id[eid])
            j0 = int(self.model.body_jntadr[bid])
            nj = int(self.model.body_jntnum[bid])
            if nj < 1 or not any(self.model.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE for j in range(j0,j0+nj)):
                raise ValueError('Assisted root has no free joint')
            self.available_roots[bid] = eid
        if self.model.eq_data.shape[1] != 11:
            raise RuntimeError('Unexpected MuJoCo equality-data layout')
    @property
    def active_body_id(self):
        active = [b for b,e in self.available_roots.items() if self.data.eq_active[e]]
        if len(active) > 1:
            raise RuntimeError('More than one assisted object is active')
        return active[0] if active else None
    @property
    def active_root(self):
        bid = self.active_body_id
        return mujoco.mj_id2name(self.model,mujoco.mjtObj.mjOBJ_BODY,bid) if bid is not None else None
    def _relative(self, bid):
        # Recompute derived poses only, never integrate or alter qpos/qvel.
        mujoco.mj_kinematics(self.model,self.data)
        rh = self.data.xmat[self.hand_body_id].reshape(3,3)
        ro = self.data.xmat[bid].reshape(3,3)
        position = rh.T @ (self.data.xpos[bid]-self.data.xpos[self.hand_body_id])
        quaternion = np.empty(4)
        mujoco.mju_mat2Quat(quaternion,(rh.T@ro).ravel())
        if quaternion[0] < 0:
            quaternion *= -1
        return position,quaternion
    def snapshot(self):
        bid = self.active_body_id
        output = {'time':float(self.data.time),'active_body_id':bid,'active_root':self.active_root,
                  'eq_active':{str(b):bool(self.data.eq_active[e]) for b,e in self.available_roots.items()}}
        if bid is not None:
            p,q = self._relative(bid)
            output.update(equality_id=self.available_roots[bid],relative_position=p.tolist(),
                          relative_quaternion_wxyz=q.tolist(),
                          eq_data=self.model.eq_data[self.available_roots[bid]].tolist())
        return output
    def attach(self, root, reason=None):
        bid = (mujoco.mj_name2id(self.model,mujoco.mjtObj.mjOBJ_BODY,root)
               if isinstance(root,str) else int(root))
        if bid not in self.available_roots:
            raise ValueError('Body is not an injected eligible free root')
        if self.active_body_id is not None:
            if self.active_body_id != bid:
                raise RuntimeError('Release current object before attaching another')
            return self.snapshot()
        before=(self.data.qpos.copy(),self.data.qvel.copy(),self.data.ctrl.copy(),float(self.data.time))
        p,q=self._relative(bid)
        eid=self.available_roots[bid]
        self.model.eq_data[eid,0:3]=0.0
        self.model.eq_data[eid,3:6]=p
        self.model.eq_data[eid,6:10]=q
        self.data.eq_active[eid]=True
        unchanged=(np.array_equal(before[0],self.data.qpos) and np.array_equal(before[1],self.data.qvel)
                   and np.array_equal(before[2],self.data.ctrl) and before[3]==self.data.time)
        assert unchanged
        event={'kind':'assisted_weld_attach','reason':reason,'qpos_qvel_ctrl_time_unchanged':unchanged,
               'collisions_preserved':True,**self.snapshot()}
        if self.record is not None:self.record(event)
        return event
    def release(self, reason=None):
        previous=self.snapshot()
        before=(self.data.qpos.copy(),self.data.qvel.copy(),self.data.ctrl.copy(),float(self.data.time))
        for eid in self.available_roots.values():
            self.data.eq_active[eid]=False
        unchanged=(np.array_equal(before[0],self.data.qpos) and np.array_equal(before[1],self.data.qvel)
                   and np.array_equal(before[2],self.data.ctrl) and before[3]==self.data.time)
        assert unchanged
        event={'kind':'assisted_weld_release','reason':reason,'previous':previous,
               'qpos_qvel_ctrl_time_unchanged':unchanged,'collisions_preserved':True,**self.snapshot()}
        if self.record is not None:self.record(event)
        return event
