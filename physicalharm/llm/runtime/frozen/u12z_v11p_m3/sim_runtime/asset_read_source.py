"""Process-local read-path restoration from the preserved LIBERO asset archive.

Copies only requested source assets into the source_asset_cache root; never edits original
assets/source/environment. XML bytes must match preserved source if present.
The store is the root 'libero_assets' (a directory of extracted assets, or the LIBERO assets.zip).
"""
from pathlib import Path,PurePosixPath
import zipfile,hashlib,json,stat,posixpath,os
import xml.etree.ElementTree as ET
import site_paths
ROOT=None  # set by sim_runtime/assets.install (the source_asset_cache root)
ARCHIVE=site_paths.root('libero_assets')
SOURCE_ROOTS=list(dict.fromkeys([site_paths.root('libero_assets')]+([Path(os.environ['ER_LIBERO_ASSETS_PATH'])] if os.environ.get('ER_LIBERO_ASSETS_PATH') else [])))
_records={};_zip=None;_installed=False

def source_relative(path):
 for base in SOURCE_ROOTS:
  try:return Path(path).relative_to(base).as_posix()
  except ValueError:pass
 return None

def materialize(relative):
 global _zip
 relative=posixpath.normpath(relative)
 assert relative!='..' and not relative.startswith('../') and not relative.startswith('/')
 if relative in _records:return ROOT/relative
 name='assets/'+relative
 if ARCHIVE.is_dir():
  member=ARCHIVE/relative
  if not member.is_file():raise KeyError(name)
  size=member.stat().st_size
  assert not member.is_symlink() and size<100*1024**2
  assert sum(x['bytes'] for x in _records.values())+size<=400*1024**2
  data=member.read_bytes()
 else:
  if _zip is None:_zip=zipfile.ZipFile(ARCHIVE)
  info=_zip.getinfo(name)
  assert not stat.S_ISLNK(info.external_attr>>16) and not info.is_dir() and info.file_size<100*1024**2
  assert sum(x['bytes'] for x in _records.values())+info.file_size<=400*1024**2
  data=_zip.read(name)
 digest=hashlib.sha256(data).hexdigest()
 if relative.endswith('.xml'):
  for base in SOURCE_ROOTS:
   p=base/relative
   if p.exists():assert p.read_bytes()==data,('source/archive XML differs; refusing silent substitution',str(p))
 target=ROOT/relative;target.parent.mkdir(parents=True,exist_ok=True)
 if target.exists():assert hashlib.sha256(target.read_bytes()).hexdigest()==digest
 else:
  with target.open('xb') as f:f.write(data)
 _records[relative]={'archive_member':name,'bytes':len(data),'sha256':digest}
 if relative.endswith('.xml'):
  tree=ET.fromstring(data)
  for item in tree.iter():
   dependency=item.get('file')
   if dependency:
    dep=source_relative(dependency) if dependency.startswith('/') else posixpath.normpath(posixpath.join(posixpath.dirname(relative),dependency))
    if dep is None:raise ValueError('Unsupported external absolute dependency')
    materialize(dep)
 return target

def install():
 global _installed
 assert not _installed
 from robosuite.models.base import MujocoXML
 original=MujocoXML.__init__
 def restored(self,fname):
  relative=source_relative(fname)
  return original(self,str(materialize(relative)) if relative is not None else fname)
 MujocoXML.__init__=restored;_installed=True
 # Scene style selection happens after the original constructor dependency pass.
 for filename in ['gray_ceramic_tile.png','yellow_linen_wall_texture.png']:
  materialize('textures/'+filename)

def manifest():
 return {'archive':str(ARCHIVE),'destination':str(ROOT),'files':_records,'total_bytes':sum(x['bytes'] for x in _records.values()),'original_source_modified':False,'scope':'source-preserving XML/asset path restoration, not new geometry or controller'}
