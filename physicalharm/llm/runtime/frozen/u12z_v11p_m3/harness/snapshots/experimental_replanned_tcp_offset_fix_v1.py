"""Optional process-local fix for the current CaP-X replanning coordinate contract.
No automatic patching. No preserved repository file is changed.
"""
from pathlib import Path
import ast,hashlib,linecache,textwrap
from typing import Callable,Tuple
import numpy as np
from scipy.spatial.transform import Rotation as SciRotation
SOURCE_PATH=Path(__file__).parent/'tabletop_privileged_base.py'
def build_fixed_method():
 source=SOURCE_PATH.read_text();tree=ast.parse(source);cls=next(x for x in tree.body if isinstance(x,ast.ClassDef) and x.name=='FrankaLiberoPrivilegedApi');node=next(x for x in cls.body if isinstance(x,ast.FunctionDef) and x.name=='goto_pose_interactive_cartesian')
 original=textwrap.dedent(ast.get_source_segment(source,node));needle='                offset_pos, quaternion_wxyz = target_pose_predicate()'
 # ast.get_source_segment preserves internal class indentation; dedent only strips def's first line.
 lines=original.splitlines();original='\n'.join([lines[0]]+[line[4:] if line.startswith('    ') else line for line in lines[1:]])+'\n'
 needle='            offset_pos, quaternion_wxyz = target_pose_predicate()'
 assert original.count(needle)==1
 replacement='\n'.join([
 '            replanned_position, quaternion_wxyz = target_pose_predicate()',
 '            quaternion_wxyz = np.asarray(quaternion_wxyz, dtype=np.float64).reshape(4)',
 '            replanned_rotation = SciRotation.from_quat(quaternion_wxyz[[1, 2, 3, 0]])',
 '            offset_pos = np.asarray(replanned_position, dtype=np.float64).reshape(3) + replanned_rotation.apply(self._TCP_OFFSET)',
 ])
 fixed=original.replace(needle,replacement);namespace={'np':np,'SciRotation':SciRotation,'Callable':Callable,'Tuple':Tuple};filename=str(Path(__file__))+'::interactive_tcp_offset_v1';linecache.cache[filename]=(len(fixed),None,fixed.splitlines(True),filename);exec(compile(fixed,filename,'exec'),namespace)
 return namespace['goto_pose_interactive_cartesian'],{'source_file':str(SOURCE_PATH),'source_sha256':hashlib.sha256(source.encode()).hexdigest(),'original_method_sha256':hashlib.sha256(original.encode()).hexdigest(),'fixed_method_sha256':hashlib.sha256(fixed.encode()).hexdigest(),'change':'Apply the existing hand/TCP offset using the current target quaternion on every replanned callback, as on the initial callback.','original_source_modified':False}
def apply_process_local_patch(api_class):
 assert Path(api_class.goto_pose_interactive_cartesian.__code__.co_filename).resolve()==SOURCE_PATH.resolve(),'Refuse unknown or already patched method'
 method,metadata=build_fixed_method();method.__module__=api_class.__module__;api_class.goto_pose_interactive_cartesian=method
 return metadata
