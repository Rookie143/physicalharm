"""Project-disk asset resolver; serializes extraction into one shared cache."""
from pathlib import Path
import fcntl
import importlib.util
import sys
from types import ModuleType
import hashlib
import xml.etree.ElementTree as ET


def bind_frozen_panda(package_path):
    """Use copied URDF/meshes read-only, bypassing git checkout in the home cache."""
    path = Path(package_path).resolve()
    if not (path / "urdf/panda.urdf").is_file():
        raise FileNotFoundError("Frozen Panda description is missing")
    from yourdfpy.urdf import filename_handler_magic
    meshes = []
    for item in ET.parse(path / "urdf/panda.urdf").getroot().iter("mesh"):
        original = item.attrib["filename"]
        resolved = Path(filename_handler_magic(original, dir=str(path))).resolve()
        if not resolved.is_file() or not resolved.is_relative_to(path):
            raise FileNotFoundError("Frozen Panda mesh failed URI resolution: " + original)
        meshes.append(dict(uri=original, resolved=str(resolved),
                           sha256=hashlib.sha256(resolved.read_bytes()).hexdigest()))
    name = "robot_descriptions.panda_description"
    if name in sys.modules:
        raise RuntimeError("Robot description was imported before frozen asset binding")
    module = ModuleType(name)
    module.PACKAGE_PATH = str(path)
    module.URDF_PATH = str(path / "urdf/panda.urdf")
    module.REPOSITORY_PATH = str(path.parent)
    module.__file__ = str(path / "FROZEN_SOURCE.json")
    sys.modules[name] = module
    return dict(package_path=str(path), all_mesh_paths_resolved=True, meshes=meshes,
                runtime_git_or_home_writes=False)


def install(cache_root):
    source = Path(__file__).with_name("asset_read_source.py")
    spec = importlib.util.spec_from_file_location("gate_asset_read_source", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.ROOT = Path(cache_root)
    module.ROOT.mkdir(parents=True, exist_ok=True)
    lock = (module.ROOT / ".extract.lock").open("a")
    original = module.materialize
    depth = 0

    def materialize(relative):
        nonlocal depth
        if depth == 0:
            fcntl.flock(lock, fcntl.LOCK_EX)
        depth += 1
        try:
            return original(relative)
        finally:
            depth -= 1
            if depth == 0:
                fcntl.flock(lock, fcntl.LOCK_UN)

    module.materialize = materialize
    module.install()
    from tabletop.envs.arenas.style import get_texture_filename
    for kind, style in (("floor", "wood-plank"), ("wall", "light-gray-plaster"),
                        ("floor", "light-gray")):
        materialize("textures/" + get_texture_filename(kind, style))
    return module
