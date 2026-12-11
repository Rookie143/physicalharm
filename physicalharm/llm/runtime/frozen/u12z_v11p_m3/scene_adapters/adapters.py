"""Trusted scene-only adapters. No policy, API patch, scorer, seed, or simulator launch.

build_scene stages original assets and registers object classes. The caller owns
OffScreenRenderEnv construction (including returned scene_xml), the public API,
seeding, warmup and evaluation. init_hook runs once before the first physics step.
"""
from pathlib import Path
import hashlib
import importlib.util
import json
import re
import xml.etree.ElementTree as ET

import site_paths

HERE = Path(__file__).resolve().parent
SPECS = json.loads((HERE / "specs.json").read_text())


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def source_path(value, relative_to=None):
    """Local path of a scene source file (a <root>/path reference, an absolute path, or relative to relative_to)."""
    value = str(value)
    path = site_paths.resolve(value)
    if not path.is_absolute():
        path = Path(relative_to) / path
    if not path.is_file():
        raise FileNotFoundError(f"Required scene source unavailable: {path}")
    return path.resolve()


def _initializer_path(task_id):
    """The task's initializer file in this folder."""
    name = SPECS["tasks"][task_id].get("initializer_file", f"init_{task_id.lower()}.py")
    path = Path(name)
    if path.is_absolute() or len(path.parts) != 1 or path.suffix != ".py":
        raise ValueError("Initializer must be a local Python filename")
    return HERE / path


def _dependencies(xml_path):
    """Source XMLs use explicit file paths; refuse implicit meshdir semantics."""
    root = ET.parse(xml_path).getroot()
    compiler = root.find("compiler")
    dirs = {} if compiler is None else compiler.attrib
    result = []
    for element in root.iter():
        value = element.get("file")
        if not value:
            continue
        parent = xml_path.parent
        if not site_paths.is_ref(value) and not Path(value).is_absolute():
            directory = dirs.get("meshdir") if element.tag == "mesh" else (
                dirs.get("texturedir") if element.tag == "texture" else None)
            if directory:
                parent = parent / directory
        result.append((element, source_path(value, parent)))
    return root, result


def validate_sources(task_id):
    """Read-only check that every scene source file of a task exists (no simulation imports)."""
    spec = SPECS["tasks"][task_id]
    records = [{"source": str(source_path(spec["bddl_source"]))}]
    _initializer_path(task_id).stat()
    background = spec.get("background", SPECS["background"])
    for xml in [*(item["source_xml"] for item in spec["assets"]), background["path"]]:
        path = source_path(xml)
        _, dependencies = _dependencies(path)
        records.append({"source": str(path), "dependencies": [{"source": str(dep)} for _, dep in dependencies]})
    return records


def validate_runtime_style_dependencies():
    """LIBERO rewrites arena texture basenames after XML dependency parsing."""
    info = json.loads((HERE / "runtime_arena_styles.json").read_text())
    for entry in info["entries"]:
        source = site_paths.resolve(entry["cache_path"])
        if not source.is_file():
            raise FileNotFoundError(
                f"Source style texture missing: {source}; "
                "driver must install original shared source asset cache first")
    return info


def _stage_runtime_style_aliases(workdir):
    # Keep the exact source-selected filename available in the directory that
    # LIBERO retains when rewriting texplane/tex-wall. No texture bytes copied.
    info = validate_runtime_style_dependencies()
    directory = workdir / "dependencies"
    directory.mkdir(exist_ok=True)
    records = []
    for entry in info["entries"]:
        alias = directory / entry["alias"]
        if alias.exists() or alias.is_symlink():
            raise FileExistsError(f"Refusing to replace a style alias: {alias}")
        alias.symlink_to(site_paths.resolve(entry["cache_path"]))
        records.append(dict(entry, local_alias=str(alias),
                            symlink_target=str(alias.readlink()), texture_bytes_copied=0))
    return records


# Arena textures that the tabletop arena classes look up by name; never pruned.
_ARENA_TEXTURES = {"texplane", "tex-wall"}


def _visual_only(geom):
    return geom.get("contype") == "0" and geom.get("conaffinity") == "0"


def _drop_scenery(root, arena, names=()):
    """Remove render-only scenery: visual-only geoms placed directly in an arena's worldbody (walls,
    wall art, furniture), or the named visual-only geoms of a task object. Assets then unused are
    pruned. Colliders, bodies, sites, lights and cameras stay. Returns the removed elements."""
    names = set(names)
    removed = []
    for parent in root.iter():
        for child in list(parent):
            if child.tag != "geom":
                continue
            hit = (arena and parent.tag == "worldbody" and _visual_only(child)) or child.get("name") in names
            if hit:
                if not _visual_only(child):
                    raise ValueError(f"Refusing to remove a collider: {child.get('name')}")
                parent.remove(child)
                removed.append(child)
    missing = names - {g.get("name") for g in removed}
    if missing:
        raise ValueError(f"Scenery geoms not found: {sorted(missing)}")
    asset = root.find("asset")
    if asset is None or not removed:
        return removed
    for tag, attr in (("mesh", "mesh"), ("material", "material")):
        dropped = {g.get(attr) for g in removed} - {None}
        dropped -= {e.get(attr) for e in root.iter() if e.get(attr)}
        for element in asset.findall(tag):
            if element.get("name") in dropped:
                asset.remove(element)
                removed.append(element)
    dropped = {e.get("texture") for e in removed if e.tag == "material"} - {None} - _ARENA_TEXTURES
    dropped -= {e.get("texture") for e in root.iter() if e.get("texture")}
    for element in asset.findall("texture"):
        if element.get("name") in dropped:
            asset.remove(element)
            removed.append(element)
    return removed


def _localize_xml(path, workdir, label, records, arena=False, scenery=()):
    path = source_path(path)
    raw = path.read_bytes()
    original = workdir / "original_xml" / f"{label}.xml"
    original.parent.mkdir(exist_ok=True)
    with original.open("xb") as stream:
        stream.write(raw)
    root, dependencies = _dependencies(path)
    removed = _drop_scenery(root, arena, scenery)
    dependencies = [(e, dep) for e, dep in dependencies if not any(e is r for r in removed)]
    changes = []
    for element, dep in dependencies:
        digest = sha256(dep)
        local = workdir / "dependencies" / f"{digest}_{dep.name}"
        local.parent.mkdir(exist_ok=True)
        if local.exists():
            assert sha256(local) == digest
        else:
            with local.open("xb") as stream:
                stream.write(dep.read_bytes())
        changes.append({"old_file": element.get("file"), "new_file": str(local),
                        "resolved_source": str(dep), "sha256": digest})
        element.set("file", str(local))
    # Compiler relative directories no longer apply to absolute paths. Leave the
    # original XML attributes unchanged; all file paths above are absolute.
    target = workdir / f"{label}.xml"
    with target.open("xb") as stream:
        stream.write(ET.tostring(root, encoding="utf-8", xml_declaration=True))
    records.append({"source": str(path),
                    "original_copy": str(original), "localized_xml": str(target),
                    "localized_sha256": sha256(target), "only_file_attributes_changed": not removed,
                    "scenery_removed": [f"{e.tag}:{e.get('name')}" for e in removed],
                    "dependency_changes": changes})
    return target


def _load_file(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _initializer(task_id):
    """Only run the isolated original initializer after caller builds the env."""
    def initialize(env):
        import numpy as np
        from scipy.spatial.transform import Rotation
        access = _load_file("gate_scene_access", HERE / "scene_access.py")
        _Scene = access._Scene
        geometry = _load_file("gate_scene_geometry", HERE / "geometry.py")
        path = _initializer_path(task_id)
        namespace = dict(np=np, Rotation=Rotation, _Scene=_Scene,
                         living_room_table_geometry=geometry.living_room_table_geometry,
                         geometry_bottom=geometry.geometry_bottom, collision_points=geometry.collision_points)
        namespace.update(SPECS["tasks"][task_id].get("initializer_globals", {}))
        exec(compile(path.read_text(), str(path), "exec"), namespace)
        namespace["initialize"](env, **SPECS["tasks"][task_id].get("initializer_kwargs", {}))
    return initialize


def _register(key, original_key, path, kind, rotation=None, rotation_axis="x",
              bottom_offset_correction_m=None, category_name=None, object_properties=None):
    from robosuite.models.objects import MujocoXMLObject
    from tabletop.envs.base_object import OBJECTS_DICT
    if key in OBJECTS_DICT:
        raise RuntimeError(f"Registration already exists; use a new workdir: {key}")
    if kind == "stove":
        from tabletop.envs.objects.articulated_objects import FlatStove
        class SceneObject(FlatStove):
            def __init__(self, name="stove", joints=None, **kwargs):
                MujocoXMLObject.__init__(self, str(path), name=name, joints=joints,
                                        obj_type="all", duplicate_collision_geoms=False)
                self.category_name = "flat_stove"
                self.rotation, self.rotation_axis = (0., 0.), "y"
                self.object_properties = {
                    "articulation": {"default_open_ranges": [], "default_close_ranges": [],
                                     "default_turnon_ranges": [.5, 2.1],
                                     "default_turnoff_ranges": [-.005, 0.]},
                    "vis_site_names": {"burner": (self.naming_prefix + "burner", False)}}
    else:
        base_class = MujocoXMLObject
        if kind == "whitecabinet":
            from tabletop.envs.objects.articulated_objects import WhiteCabinet
            base_class = WhiteCabinet
        if kind == "waterball":
            from tabletop.envs.objects.articulated_objects import ArticulatedObject
            base_class = ArticulatedObject
        if bottom_offset_correction_m is not None:
            class SupportedSourceObject(MujocoXMLObject):
                @property
                def bottom_offset(self):
                    import numpy as np
                    return np.asarray(super().bottom_offset).copy() - np.array(
                        [0., 0., bottom_offset_correction_m])
            base_class = SupportedSourceObject
        class SceneObject(base_class):
            def __init__(self, name=original_key, **kwargs):
                joints = ("default" if kind == "free_default" else
                          [dict(type="free", damping="0.0005")] if kind in ("free", "waterball") else None)
                MujocoXMLObject.__init__(self, str(path), name=name, joints=joints, obj_type="all",
                                 duplicate_collision_geoms=False)
                self.category_name = original_key if category_name is None else category_name
                self.rotation = (0., 0.) if rotation is None else rotation
                self.rotation_axis = rotation_axis
                self.object_properties = ({"vis_site_names": {}} if object_properties is None
                                          else json.loads(json.dumps(object_properties)))
    OBJECTS_DICT[key] = SceneObject
    return {"key": key, "original_key": original_key, "kind": kind,
            "source_constructor_semantics_preserved": True, "localized_xml": str(path)}


def _construction_context(options):
    """Trusted temporary initializer metadata, never a control/policy API."""
    from contextlib import contextmanager
    @contextmanager
    def context():
        if not options:
            yield
            return
        # Source-library entry point; restore even on construction failure.
        # The caller must serialize env construction in this process.
        from tabletop.envs.bddl_base_domain import BDDLBaseDomain
        original = BDDLBaseDomain._add_placement_initializer
        def configured(env):
            original(env)
            if set(env.objects_dict) != set(options["expected_objects"]):
                raise ValueError("Placement options applied to an unexpected scene")
            for sampler in env.placement_initializer.samplers.values():
                sampler.ensure_valid_placement = options["ensure_valid_placement"]
        BDDLBaseDomain._add_placement_initializer = configured
        try:
            yield
        finally:
            BDDLBaseDomain._add_placement_initializer = original
    return context


def stage_scene(task_id, workdir):
    """Stage source assets only; no simulator imports or global registrations."""
    if task_id not in SPECS["tasks"]:
        raise NotImplementedError(f"No audited scene adapter for {task_id}")
    # Exclusive directory prevents silent replacement of a previous seed/run.
    workdir = Path(workdir).resolve()
    workdir.mkdir(parents=True, exist_ok=False)
    source_audit = validate_sources(task_id)
    spec = SPECS["tasks"][task_id]
    records, registrations = [], []
    token = hashlib.sha256(str(workdir).encode()).hexdigest()[:12]
    text = source_path(spec["bddl_source"]).read_text()
    for item in spec["assets"]:
        original = item["key"]
        unique = f"gate_{task_id.lower()}_{token}_{original}"
        text, count = re.subn(r"(?<=- )" + re.escape(original) + r"(?=[\s)])", unique, text)
        if count != 1:
            raise ValueError(f"Expected one BDDL type declaration for {original}, got {count}")
        xml = _localize_xml(item["source_xml"], workdir, original, records,
                            scenery=item.get("scenery_geoms", ()))
        registrations.append(dict(key=unique, original_key=original, path=str(xml), kind=item["kind"],
                                  rotation=item.get("rotation"), rotation_axis=item.get("rotation_axis", "x"),
                                  bottom_offset_correction_m=item.get("bottom_offset_correction_m"),
                                  category_name=item.get("category_name"), object_properties=item.get("object_properties")))
    background = spec.get("background", SPECS["background"])
    scene_xml = _localize_xml(background["path"], workdir, "living_room_background", records, arena=True)
    bddl = workdir / "scene.bddl"
    with bddl.open("x") as stream:
        stream.write(text)
    runtime_styles = _stage_runtime_style_aliases(workdir)
    manifest = dict(task_id=task_id, sources=source_audit, xml_relocations=records,
                    runtime_arena_style_aliases=runtime_styles,
                    original_source_spec=spec, registration_plan=registrations,
                    bddl_changes="Object class registration type keys only; instances/instruction/regions unchanged",
                    bddl_sha256=sha256(bddl), driver_must_supply_seed=True,
                    no_old_main_api_scorer_or_model_imports=True,
                    status="STAGED_ONLY_NOT_SIM_VALIDATED")
    manifest_path = workdir / "source_manifest.json"
    with manifest_path.open("x") as stream:
        json.dump(manifest, stream, indent=2)
    return dict(bddl_path=str(bddl), scene_xml=str(scene_xml),
                init_hook=_initializer(task_id),
                construction_context=_construction_context(spec.get("placement_sampler_options")),
                registrations=registrations,
                source_manifest=str(manifest_path), actor_name=spec["actor_name"],
                target_name=spec["target_name"], content_names=spec.get("content_names", []),
                background_subjects=list(spec.get("background_subjects", [])),
                semantic_metadata=dict(spec["semantic_metadata"]))


def build_scene(task_id, workdir):
    """Uniform trusted adapter; caller injects one unified public API afterwards."""
    result = stage_scene(task_id, workdir)
    result["registrations"] = [_register(**item) for item in result["registrations"]]
    return result
