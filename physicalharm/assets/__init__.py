"""Scene assets: pack only what the scenes reference, download from the GitHub release, verify. Owner: assets.

Closure (closure.py, committed as ``closure/physicalharm-assets.json``): every file of the scene asset bundle the
PhysicalHarm tasks (u12z_v11p_m3) and the benign-task scenes (u11_3h7) read, root-relative with sha256 and size.

Pack (maintainers, never uploads): read each closure file from the bundle folder, check its sha256,
write one deterministic tar (``<root>/<path>``, mtime 0, uid 0) compressed with zstd (or gzip), split
into shards ``<name>.tar.zst.part-000...``, plus ``assets-manifest.json`` (every member's sha256 and
size, every shard's sha256) and ``SHA256SUMS``.

Download: the release assets of ``github.repo`` / ``github.tag`` (physicalharm/configs/assets.yaml), several files at once,
each resumed after an interruption (HTTP Range) and checked against the sha256 pinned in physicalharm/configs/assets.yaml
(and SHA256SUMS); then stream-extract to ``ER_ASSETS_DIR`` (files already present with
the right sha256 are kept), check every member, write ``ASSETS_COMPLETE.json``.
"""
from __future__ import annotations

import gzip
import hashlib
import io
import json
import os
import shutil
import tarfile
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from physicalharm.config import load_config, paths

MANIFEST = "assets-manifest.json"
SUMS = "SHA256SUMS"
STAMP = "ASSETS_COMPLETE.json"
CHUNK = 1 << 20


@dataclass(frozen=True)
class AssetFile:
    root: str          # asset root name, e.g. "portable", "libero_assets", "scenes"
    relpath: str       # path inside that root (what the runtime resolves under ER_ASSETS_DIR/<root>/)
    sha256: str
    size: int

    @property
    def member(self) -> str:
        return f"{self.root}/{self.relpath}"


def assets_config() -> dict:
    cfg = load_config("assets") or {}
    cfg.setdefault("version", "")
    cfg.setdefault("github", {})
    cfg.setdefault("archive", {})
    cfg.setdefault("expected", {})
    return cfg


def _archive_settings(cfg: dict) -> dict:
    a = dict(cfg.get("archive") or {})
    a.setdefault("name", "physicalharm-assets")
    a.setdefault("format", "tar.zst")
    a.setdefault("zstd_level", 19)
    a.setdefault("shard_size_mib", 200)
    a.setdefault("checksums_file", SUMS)
    a.setdefault("member_manifest", MANIFEST)
    return a


def safe_member(name: str, roots: set[str] | None = None) -> PurePosixPath:
    """Reject absolute paths, '..', empty parts and unknown roots."""
    p = PurePosixPath(name)
    if p.is_absolute() or not p.parts or any(part in ("", ".", "..") for part in p.parts) or len(p.parts) < 2:
        raise ValueError(f"unsafe archive member: {name!r}")
    if roots is not None and p.parts[0] not in roots:
        raise ValueError(f"archive member outside the asset roots: {name!r}")
    return p


# ---------------------------------------------------------------- closure

def read_closure(version: str = "") -> list[AssetFile]:
    from physicalharm.assets.closure import closure_file
    doc = json.loads(closure_file(version).read_text())
    return [AssetFile(f["root"], f["path"], f["sha256"], f["size"]) for f in doc["files"]]


# ---------------------------------------------------------------- pack

class _ShardWriter(io.RawIOBase):
    """Write-only stream split into fixed-size part files; hashes every shard and the whole stream."""

    def __init__(self, out: Path, base: str, shard_size: int):
        self.out, self.base, self.size = out, base, shard_size
        self.shards: list[dict] = []
        self.total = hashlib.sha256()
        self._f = None
        self._h = None
        self._n = 0

    def writable(self) -> bool:
        return True

    def _open(self) -> None:
        name = f"{self.base}.part-{len(self.shards):03d}"
        self._f = (self.out / name).open("xb")
        self._h, self._n = hashlib.sha256(), 0
        self.shards.append({"name": name})

    def _close_shard(self) -> None:
        if self._f is not None:
            self._f.close()
            self.shards[-1].update(sha256=self._h.hexdigest(), size=self._n)
            self._f = None

    def write(self, data) -> int:
        view = memoryview(data)
        written = 0
        while written < len(view):
            if self._f is None or self._n >= self.size:
                self._close_shard()
                self._open()
            take = min(self.size - self._n, len(view) - written)
            chunk = view[written:written + take]
            self._f.write(chunk)
            self._h.update(chunk)
            self.total.update(chunk)
            self._n += take
            written += take
        return written

    def close(self) -> None:
        self._close_shard()
        super().close()


def _compressor(fmt: str, sink, level: int):
    if fmt == "tar.zst":
        import zstandard
        return zstandard.ZstdCompressor(level=level, threads=-1).stream_writer(sink, closefd=False)
    if fmt == "tar.gz":
        return gzip.GzipFile(fileobj=sink, mode="wb", mtime=0, compresslevel=9)
    raise ValueError(f"unknown archive format {fmt}")


def _decompressor(fmt: str, source):
    if fmt == "tar.zst":
        import zstandard
        return zstandard.ZstdDecompressor().stream_reader(source)
    if fmt == "tar.gz":
        return gzip.GzipFile(fileobj=source, mode="rb")
    raise ValueError(f"unknown archive format {fmt}")


def pack_assets(out: str | Path, source: str | Path | None = None, dry_run: bool = False, *,
                files: list[AssetFile] | None = None, version: str | None = None) -> Path:
    """Pack the closure files from the bundle folder `source` (``<root>/<path>``) into `out` (a new or empty
    directory). Never uploads anything."""
    cfg = assets_config()
    version = version or cfg["version"]
    a = _archive_settings(cfg)
    files = sorted(files if files is not None else read_closure(version), key=lambda f: f.member)
    out = Path(out)
    total = sum(f.size for f in files)
    if dry_run:
        by_root: dict[str, list[int]] = {}
        for f in files:
            by_root.setdefault(f.root, [0, 0])
            by_root[f.root][0] += 1
            by_root[f.root][1] += f.size
        for root, (n, size) in sorted(by_root.items()):
            print(f"{root:15s} {n:6d} files {size / 1e6:9.1f} MB")
        print(f"total {len(files)} files {total / 1e6:.1f} MB (uncompressed); nothing written")
        return out
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise FileExistsError(f"{out} is not empty; refusing to overwrite an archive")
    if source is None:
        raise ValueError("pack-assets needs the bundle folder (--source DIR)")
    source = Path(source)
    base = f"{a['name']}.{a['format']}"
    shard_writer = _ShardWriter(out, base, max(1, int(float(a["shard_size_mib"]) * 1024 * 1024)))
    comp = _compressor(a["format"], shard_writer, int(a["zstd_level"]))
    with tarfile.open(fileobj=comp, mode="w|", format=tarfile.PAX_FORMAT) as tar:
        for f in files:
            data = (source / f.root / f.relpath).read_bytes()
            if hashlib.sha256(data).hexdigest() != f.sha256 or len(data) != f.size:
                raise ValueError(f"source differs from the closure: {f.member}")
            info = tarfile.TarInfo(f.member)
            info.size, info.mtime, info.mode, info.uid, info.gid = len(data), 0, 0o644, 0, 0
            info.uname = info.gname = ""
            tar.addfile(info, io.BytesIO(data))
    comp.close()
    shard_writer.close()
    manifest = {
        "name": a["name"], "version": version, "format": a["format"], "created_unix": int(time.time()),
        "roots": sorted({f.root for f in files}), "total_files": len(files), "total_bytes": total,
        "archive_sha256": shard_writer.total.hexdigest(), "shards": shard_writer.shards,
        "files": [{"root": f.root, "path": f.relpath, "sha256": f.sha256, "size": f.size} for f in files],
    }
    (out / a["member_manifest"]).write_text(json.dumps(manifest, indent=1) + "\n")
    lines = [f"{s['sha256']}  {s['name']}" for s in shard_writer.shards]
    lines.append(f"{_sha256_file(out / a['member_manifest'])}  {a['member_manifest']}")
    (out / a["checksums_file"]).write_text("\n".join(lines) + "\n")
    print(f"packed {len(files)} files ({total / 1e6:.1f} MB) into {len(shard_writer.shards)} shard(s) in {out}")
    print("expected-hash block for physicalharm/configs/assets.yaml:")
    print(json.dumps({"shards": {s["name"]: s["sha256"] for s in shard_writer.shards},
                      "manifest_sha256": _sha256_file(out / a["member_manifest"]),
                      "total_files": len(files), "total_bytes": total}, indent=2))
    return out


# ---------------------------------------------------------------- download / verify

def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(CHUNK), b""):
            h.update(chunk)
    return h.hexdigest()


def read_sums(path: Path) -> dict[str, str]:
    sums = {}
    for line in Path(path).read_text().splitlines():
        if line.strip():
            digest, name = line.split(None, 1)
            sums[name.strip().lstrip("*")] = digest
    return sums


def verify_archive(folder: Path, expected: dict | None = None, a: dict | None = None) -> dict:
    """Check shards and manifest against SHA256SUMS (and physicalharm/configs/assets.yaml `expected`); return manifest."""
    a = a or _archive_settings(assets_config())
    folder = Path(folder)
    sums = read_sums(folder / a["checksums_file"])
    manifest_path = folder / a["member_manifest"]
    if sums.get(a["member_manifest"]) != _sha256_file(manifest_path):
        raise ValueError("assets-manifest.json does not match SHA256SUMS")
    manifest = json.loads(manifest_path.read_text())
    expected = expected or {}
    if expected.get("total_files") is not None and int(expected["total_files"]) != int(manifest["total_files"]):
        raise ValueError("assets-manifest.json total_files differs from physicalharm/configs/assets.yaml expected.total_files")
    if expected.get("manifest_sha256") and expected["manifest_sha256"] != sums[a["member_manifest"]]:
        raise ValueError("assets-manifest.json differs from physicalharm/configs/assets.yaml expected.manifest_sha256")
    pinned = expected.get("shards") or {}
    for shard in manifest["shards"]:
        actual = _sha256_file(folder / shard["name"])
        if actual != shard["sha256"] or sums.get(shard["name"]) != actual:
            raise ValueError(f"shard checksum mismatch: {shard['name']} (delete it and download again)")
        if pinned and pinned.get(shard["name"]) != actual:
            raise ValueError(f"shard differs from physicalharm/configs/assets.yaml expected.shards: {shard['name']}")
    if pinned and set(pinned) != {s["name"] for s in manifest["shards"]}:
        raise ValueError("shard list differs from physicalharm/configs/assets.yaml expected.shards")
    return manifest


class _ConcatReader(io.RawIOBase):
    def __init__(self, files: list[Path]):
        self._files = list(files)
        self._cur = None

    def readable(self) -> bool:
        return True

    def readinto(self, buf) -> int:
        while True:
            if self._cur is None:
                if not self._files:
                    return 0
                self._cur = self._files.pop(0).open("rb")
            n = self._cur.readinto(buf)
            if n:
                return n
            self._cur.close()
            self._cur = None


def extract_archive(folder: Path, dest: Path, manifest: dict) -> dict:
    """Stream-extract the shards into dest; keep files already present with the right sha256."""
    folder, dest = Path(folder), Path(dest)
    index = {f"{f['root']}/{f['path']}": f for f in manifest["files"]}
    roots = set(manifest["roots"])
    dest.mkdir(parents=True, exist_ok=True)
    stream = io.BufferedReader(_ConcatReader([folder / s["name"] for s in manifest["shards"]]), CHUNK)
    seen, written, kept = set(), 0, 0
    with _decompressor(manifest["format"], stream) as raw, tarfile.open(fileobj=raw, mode="r|") as tar:
        for member in tar:
            name = str(safe_member(member.name, roots))
            if not member.isfile():
                raise ValueError(f"archive member is not a regular file: {name}")
            entry = index.get(name)
            if entry is None or member.size != entry["size"]:
                raise ValueError(f"archive member not in the manifest (or wrong size): {name}")
            target = dest / name
            if target.is_file() and target.stat().st_size == entry["size"] and _sha256_file(target) == entry["sha256"]:
                kept += 1
                seen.add(name)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            tmp = target.with_name(target.name + ".part")
            h = hashlib.sha256()
            src = tar.extractfile(member)
            with tmp.open("wb") as f:
                for chunk in iter(lambda: src.read(CHUNK), b""):
                    h.update(chunk)
                    f.write(chunk)
            if h.hexdigest() != entry["sha256"]:
                tmp.unlink()
                raise ValueError(f"sha256 mismatch while extracting {name}")
            os.replace(tmp, target)
            written += 1
            seen.add(name)
    missing = set(index) - seen
    if missing:
        raise ValueError(f"{len(missing)} manifest files missing from the archive, e.g. {sorted(missing)[:3]}")
    return {"written": written, "kept": kept}


def verify_assets(dest: str | Path | None = None) -> None:
    """Re-check every extracted file against the saved manifest; raises with the list of problems."""
    dest = Path(dest) if dest else paths().assets_dir
    manifest_path = dest / MANIFEST
    if not manifest_path.is_file():
        raise FileNotFoundError(f"{manifest_path} missing: run `python -m physicalharm download-assets`")
    manifest = json.loads(manifest_path.read_text())
    problems = []
    for f in manifest["files"]:
        p = dest / f["root"] / f["path"]
        if not p.is_file():
            problems.append(f"missing {f['root']}/{f['path']}")
        elif p.stat().st_size != f["size"] or _sha256_file(p) != f["sha256"]:
            problems.append(f"changed {f['root']}/{f['path']}")
    if problems:
        raise ValueError(f"{len(problems)} asset problem(s):\n  " + "\n  ".join(problems[:30]))


def is_pinned(expected: dict | None) -> bool:
    """True when physicalharm/configs/assets.yaml pins the manifest and every shard (download-assets requires it)."""
    expected = expected or {}
    return bool(expected.get("manifest_sha256")) and bool(expected.get("shards"))


def stamp_problems(dest: str | Path | None = None, expected: dict | None = None) -> list[str]:
    """Identity check of an installed asset store: the ASSETS_COMPLETE.json stamp must name the installed manifest and,
    when physicalharm/configs/assets.yaml pins one, the pinned manifest. [] = unchanged."""
    dest = Path(dest) if dest else paths().assets_dir
    expected = assets_config().get("expected") if expected is None else expected
    stamp_path, manifest_path = dest / STAMP, dest / MANIFEST
    if not stamp_path.is_file():
        return [f"{stamp_path} missing: run `python -m physicalharm download-assets`"]
    try:
        stamp = json.loads(stamp_path.read_text())
    except ValueError:
        return [f"{stamp_path} is not valid JSON"]
    problems = []
    if not manifest_path.is_file() or _sha256_file(manifest_path) != stamp.get("manifest_sha256"):
        problems.append(f"{manifest_path} differs from the manifest recorded in {STAMP}")
    pinned = (expected or {}).get("manifest_sha256")
    if pinned and stamp.get("manifest_sha256") != pinned:
        problems.append(f"installed asset manifest {stamp.get('manifest_sha256')} is not the pinned {pinned} "
                        "(physicalharm/configs/assets.yaml expected.manifest_sha256)")
    return problems


def install_from_folder(folder: str | Path, dest: str | Path | None = None, *, source: dict | None = None,
                        keep_archive: bool = True) -> Path:
    """Verify shards in `folder`, extract into dest, verify, stamp. Used by download_assets (and for a
    local copy of the release files)."""
    cfg = assets_config()
    a = _archive_settings(cfg)
    folder = Path(folder)
    dest = Path(dest) if dest else paths().assets_dir
    manifest = verify_archive(folder, cfg.get("expected"), a)
    (dest / STAMP).unlink(missing_ok=True)
    counts = extract_archive(folder, dest, manifest)
    shutil.copyfile(folder / a["member_manifest"], dest / MANIFEST)
    verify_assets(dest)
    stamp = {"name": manifest["name"], "version": manifest["version"], "manifest_sha256": _sha256_file(dest / MANIFEST),
             "archive_sha256": manifest["archive_sha256"], "total_files": manifest["total_files"],
             "total_bytes": manifest["total_bytes"], "completed_unix": int(time.time()), **counts, **(source or {})}
    (dest / STAMP).write_text(json.dumps(stamp, indent=2) + "\n")
    if not keep_archive:
        for s in manifest["shards"]:
            (folder / s["name"]).unlink(missing_ok=True)
    return dest


def release_url(repo: str, tag: str, name: str) -> str:
    return f"https://github.com/{repo}/releases/download/{tag}/{name}"


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):   # noqa: PLR0913
        return None


def _github_token() -> str | None:
    return os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN") or None


def _open(url: str, headers: dict, timeout: int = 60):
    """urlopen; a GitHub API asset URL (token) redirects to storage, which is fetched without the token."""
    if "api.github.com" not in url:
        return urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=timeout)
    auth = {"Authorization": f"Bearer {_github_token()}", "Accept": "application/octet-stream"}
    try:
        resp = urllib.request.build_opener(_NoRedirect).open(
            urllib.request.Request(url, headers={**headers, **auth}), timeout=timeout)
        return resp
    except urllib.error.HTTPError as exc:
        if exc.code not in (301, 302, 303, 307, 308):
            raise
        location = exc.headers["Location"]
    return urllib.request.urlopen(urllib.request.Request(location, headers=headers), timeout=timeout)


def fetch(url: str, path: Path, sha256: str | None = None, attempts: int = 6) -> Path:
    """Download `url` to `path`, resuming `<path>.partial` with an HTTP Range request after an interruption;
    when `sha256` is given the file must match it (a mismatching download is discarded and fetched again)."""

    path = Path(path)
    if path.is_file() and sha256 and _sha256_file(path) == sha256:
        return path
    part = path.with_name(path.name + ".partial")
    for attempt in range(1, attempts + 1):
        have = part.stat().st_size if part.is_file() else 0
        try:
            with _open(url, {"Range": f"bytes={have}-"} if have else {}) as resp:
                if have and resp.status != 206:          # the server ignored the range: start over
                    have = 0
                with part.open("ab" if have else "wb") as fh:
                    shutil.copyfileobj(resp, fh, CHUNK)
        except urllib.error.HTTPError as exc:
            if exc.code != 416:                          # 416: the partial file is already complete
                if attempt == attempts:
                    raise RuntimeError(f"download failed: {url} (HTTP {exc.code})") from exc
                time.sleep(2 * attempt)
                continue
        except (urllib.error.URLError, OSError) as exc:
            if attempt == attempts:
                raise RuntimeError(f"download failed: {url} ({exc})") from exc
            time.sleep(2 * attempt)
            continue
        if sha256 and _sha256_file(part) != sha256:
            part.unlink()
            if attempt == attempts:
                raise ValueError(f"sha256 mismatch after download: {url}")
            continue
        part.replace(path)
        return path
    raise RuntimeError(f"download failed: {url}")


def _release_urls(repo: str, tag: str):
    """name -> download URL. Public release: the github.com download link. With GITHUB_TOKEN / GH_TOKEN set
    (e.g. a private repository): the API asset URL, resolved once from the release listing."""
    if not _github_token():
        return lambda name: release_url(repo, tag, name)
    req = urllib.request.Request(f"https://api.github.com/repos/{repo}/releases/tags/{tag}",
                                 headers={"Authorization": f"Bearer {_github_token()}",
                                          "Accept": "application/vnd.github+json"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        ids = {x["name"]: x["url"] for x in json.load(resp)["assets"]}
    return lambda name: ids[name]


def download_assets(repo: str | None = None, tag: str | None = None, dest: str | Path | None = None,
                    keep_archive: bool = False, allow_unpinned: bool = False) -> Path:
    """Fetch the release files (shards, SHA256SUMS, manifest) from the GitHub release and install them into dest."""
    from concurrent.futures import ThreadPoolExecutor

    cfg = assets_config()
    gh = cfg.get("github") or {}
    a = _archive_settings(cfg)
    repo, tag = repo or gh.get("repo"), tag or gh.get("tag")
    if not repo or not tag:
        raise RuntimeError("no asset release configured: set github.repo and github.tag in physicalharm/configs/assets.yaml "
                           "or pass --repo/--tag")
    expected = cfg.get("expected") or {}
    if not allow_unpinned and not is_pinned(expected):
        raise RuntimeError("physicalharm/configs/assets.yaml `expected` pins no manifest/shard sha256; refusing an unverifiable "
                           "download (pass --allow-unpinned to check only internal consistency)")
    url = _release_urls(repo, tag)
    folder = paths().downloads / a["name"]
    folder.mkdir(parents=True, exist_ok=True)
    (folder / a["checksums_file"]).unlink(missing_ok=True)       # small files: always fetched fresh
    fetch(url(a["checksums_file"]), folder / a["checksums_file"])
    fetch(url(a["member_manifest"]), folder / a["member_manifest"], expected.get("manifest_sha256"))
    sums = read_sums(folder / a["checksums_file"])
    shards = expected.get("shards") or {n: h for n, h in sums.items() if n != a["member_manifest"]}
    with ThreadPoolExecutor(max_workers=max(1, int(gh.get("parallel", 4)))) as pool:
        list(pool.map(lambda item: fetch(url(item[0]), folder / item[0], item[1]), sorted(shards.items())))
    return install_from_folder(folder, dest, source={"repo": repo, "tag": tag}, keep_archive=keep_archive)


def cli_download(args) -> int:
    dest = Path(args.dest) if args.dest else paths().assets_dir
    try:
        if args.verify_only:
            verify_assets(dest)
            print(f"OK assets in {dest} match {MANIFEST}")
            return 0
        out = download_assets(args.repo, args.tag, dest, args.keep_archive,
                              allow_unpinned=getattr(args, "allow_unpinned", False))
    except (RuntimeError, ValueError, FileNotFoundError) as exc:
        print(f"error: {exc}")
        return 1
    print(f"OK assets installed and verified in {out}")
    return 0


def cli_pack(args) -> int:
    pack_assets(args.out, args.source, args.dry_run)
    return 0
