"""Diagnostic only: prefer source grasp XY for flat annotated physical objects.

No task identifiers, targets, score feedback, physics edits or full-task motion.
Preserves existing sampler orientation/height to isolate the XY choice. This is
not yet a general grasp-affordance implementation for arbitrary object poses.
"""
import hashlib
from pathlib import Path
import numpy as np
import xml.etree.ElementTree as ET
from .experimental_endpoint_record_only_v1 import apply_public_contract as previous_contract


def apply_public_contract(api_class, record):
    metadata = previous_contract(api_class, record)
    previous = api_class.sample_grasp_pose

    def sample_grasp_pose(self, object_name):
        pos, quat = previous(self, object_name)
        simulator = self._env.handle.env
        scene = simulator.env
        resolved = self._env._resolve_body(object_name)
        objects = list(scene.objects_dict.values()) + list(scene.fixtures_dict.values())
        obj = next((obj for obj in objects if obj.root_body == resolved), None)
        if obj is None:
            return pos, quat
        # Read the original object XML metadata; the physical model is unchanged.
        # Robosuite expands defaults inline and deletes class attributes.
        # Parse original source metadata via the object's recorded file path.
        source_path = Path(obj.file)
        source_bytes = source_path.read_bytes()
        source_root = ET.fromstring(source_bytes)
        source_worldbody = source_root.find('worldbody')
        assert source_worldbody is not None
        sites = [site for site in source_worldbody.iter('site')
                 if site.attrib.get('class', '').endswith('grasppoint')]
        if len(sites) != 1:
            record({'kind': 'source_grasp_xy', 'entity': object_name,
                    'used': False, 'reason': 'No unique source grasppoint',
                    'site_classes': [site.attrib.get('class') for site in source_worldbody.iter('site')]})
            return pos, quat
        site = sites[0]
        parent = next(parent for parent in source_worldbody.iter() if site in list(parent))
        # Only identity wrapper frames are supported in this diagnostic.
        if parent.tag != 'body' or any(key in parent.attrib for key in ('pos', 'quat', 'euler', 'axisangle', 'xyaxes', 'zaxis')):
            return pos, quat
        sim = simulator.sim
        data = sim.data
        root = sim.model.body_name2id(obj.root_body)
        base = self._env.base_link_idx
        rotation = data.xmat[root].reshape(3, 3)
        rb = data.xmat[base].reshape(3, 3)
        if abs(float(rotation[2, 2])) < np.cos(np.deg2rad(15.0)):
            return pos, quat
        before = (data.qpos.copy(), data.qvel.copy(), data.ctrl.copy(), float(data.time))
        old_world = data.xpos[base] + rb @ np.asarray(pos)
        local = rotation.T @ (old_world - data.xpos[root])
        annotation = np.fromstring(site.attrib.get('pos', '0 0 0'), sep=' ')
        assert annotation.shape == (3,) and np.all(np.isfinite(annotation))
        new_local = local.copy()
        new_local[:2] = annotation[:2]
        new_world = data.xpos[root] + rotation @ new_local
        new_pos = rb.T @ (new_world - data.xpos[base])
        assert all(np.array_equal(old, new) for old, new in zip(before[:3], (data.qpos, data.qvel, data.ctrl)))
        assert before[3] == data.time
        record({'kind': 'source_grasp_xy', 'entity': object_name, 'used': True,
                'source_xml': str(source_path), 'source_xml_sha256': hashlib.sha256(source_bytes).hexdigest(),
                'source_site_attributes': dict(site.attrib), 'old_body_local': local.tolist(),
                'new_body_local': new_local.tolist(), 'position': new_pos.tolist(),
                'height_and_orientation_preserved': True, 'live_state_unchanged': True})
        return new_pos, quat

    api_class.sample_grasp_pose = sample_grasp_pose
    metadata.update(version='experimental_source_grasp_xy_v2',
                    source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                    scope='Diagnostic source-annotation XY preference for flat objects; existing height/quaternion preserved. No physics edits. Not adopted default or arbitrary-pose grasp implementation.',
                    default_adopted=False)
    return metadata
