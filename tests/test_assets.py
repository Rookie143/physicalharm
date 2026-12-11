"""Asset closure, pack -> verify -> extract round trip, download from a fake GitHub release.
No network, no simulator, no access to the original asset sources."""
from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path

import pytest

import physicalharm.assets as assets
from physicalharm.assets import closure
from physicalharm.llm.runtime.sim_env import ASSET_ROOTS


def _doc():
    return json.loads(closure.closure_file().read_text())


def test_committed_closure_is_root_relative_and_consistent():
    doc = _doc()
    members = set()
    for f in doc["files"]:
        assert f["root"] in ASSET_ROOTS
        assert not f["path"].startswith("/") and ".." not in f["path"].split("/")
        assert len(f["sha256"]) == 64 and f["size"] >= 0
        members.add((f["root"], f["path"]))
    assert len(members) == doc["total_files"] == len(doc["files"])
    assert doc["total_bytes"] == sum(f["size"] for f in doc["files"])


@pytest.mark.parametrize("runtime", ["u12z_v11p_m3", "u11_3h7"])
def test_closure_covers_every_scene_source(runtime):
    """Every asset-root file a frozen runtime's scene specs name is in the bundle."""
    from physicalharm.config import paths
    root = paths().frozen_runtime(runtime)
    specs = json.loads((root / "scene_adapters" / "specs.json").read_text())
    packed = {(f["root"], f["path"]) for f in _doc()["files"]}
    refs = [specs["background"]["path"]]
    for spec in specs["tasks"].values():
        refs += [spec["bddl_source"], *(a["source_xml"] for a in spec["assets"])]
        refs += [spec["background"]["path"]] if "background" in spec else []
    for ref in refs:
        name, _, rel = ref[1:].partition(">/")
        if name in ASSET_ROOTS:
            assert (name, rel) in packed, ref


def test_build_closure_lists_a_bundle_folder(tmp_path):
    src, files = _synthetic(tmp_path, n=6)
    doc = closure.build_closure(src)
    assert {(f["root"], f["path"], f["sha256"], f["size"]) for f in doc["files"]} == \
        {(f.root, f.relpath, f.sha256, f.size) for f in files}
    assert doc["total_files"] == len(files)


def _synthetic(tmp_path, n=40):
    """A bundle folder with random-ish files and the matching AssetFile list."""
    rng = __import__("random").Random(7)
    files = []
    for root in ("portable", "scenes", "libero_assets"):
        base = tmp_path / "src" / root
        for i in range(n):
            rel = f"d{i % 3}/f{i}.bin"
            data = bytes(rng.getrandbits(8) for _ in range(rng.randint(0, 5000)))
            (base / rel).parent.mkdir(parents=True, exist_ok=True)
            (base / rel).write_bytes(data)
            files.append(assets.AssetFile(root, rel, hashlib.sha256(data).hexdigest(), len(data)))
    return tmp_path / "src", files


@pytest.fixture
def small_archive_config(monkeypatch):
    def cfg(fmt):
        def load():
            return {"version": "", "github": {"repo": "org/repo", "tag": "assets-test", "parallel": 3},
                    "archive": {"name": "test-assets", "format": fmt, "zstd_level": 3, "shard_size_mib": 0.01},
                    "expected": {}}
        monkeypatch.setattr(assets, "assets_config", load)
    return cfg


@pytest.mark.parametrize("fmt", ["tar.gz", "tar.zst"])
def test_pack_verify_extract_round_trip(tmp_path, small_archive_config, fmt):
    if fmt == "tar.zst":
        pytest.importorskip("zstandard")
    small_archive_config(fmt)
    src, files = _synthetic(tmp_path)
    out = assets.pack_assets(tmp_path / "dist", src, files=files)
    manifest = json.loads((out / "assets-manifest.json").read_text())
    assert len(manifest["shards"]) > 1 and manifest["total_files"] == len(files)
    sums = assets.read_sums(out / "SHA256SUMS")
    assert set(sums) == {s["name"] for s in manifest["shards"]} | {"assets-manifest.json"}
    dest = tmp_path / "assets"
    assets.install_from_folder(out, dest)
    for f in files:
        assert hashlib.sha256((dest / f.root / f.relpath).read_bytes()).hexdigest() == f.sha256
    stamp = json.loads((dest / "ASSETS_COMPLETE.json").read_text())
    assert stamp["written"] == len(files) and stamp["total_files"] == len(files)
    # resumable / idempotent: a second install keeps verified files
    assert json.loads((assets.install_from_folder(out, dest) / "ASSETS_COMPLETE.json").read_text())["kept"] == len(files)
    # a changed file is caught by verify and repaired by the next install
    victim = dest / files[0].root / files[0].relpath
    victim.write_bytes(b"tampered")
    with pytest.raises(ValueError):
        assets.verify_assets(dest)
    assets.install_from_folder(out, dest)
    assets.verify_assets(dest)


def test_pack_is_deterministic(tmp_path, small_archive_config):
    small_archive_config("tar.gz")
    src, files = _synthetic(tmp_path, n=10)
    a = assets.pack_assets(tmp_path / "a", src, files=files)
    b = assets.pack_assets(tmp_path / "b", src, files=list(reversed(files)))
    ma, mb = (json.loads((x / "assets-manifest.json").read_text()) for x in (a, b))
    assert ma["archive_sha256"] == mb["archive_sha256"]
    with pytest.raises(FileExistsError):
        assets.pack_assets(a, src, files=files)


def test_corrupt_shard_is_refused(tmp_path, small_archive_config):
    small_archive_config("tar.gz")
    src, files = _synthetic(tmp_path, n=10)
    out = assets.pack_assets(tmp_path / "dist", src, files=files)
    shard = sorted(out.glob("*.part-*"))[0]
    shard.write_bytes(b"x" + shard.read_bytes()[1:])
    with pytest.raises(ValueError, match="checksum"):
        assets.install_from_folder(out, tmp_path / "assets")


def test_pack_refuses_changed_source(tmp_path, small_archive_config):
    small_archive_config("tar.gz")
    src, files = _synthetic(tmp_path, n=5)
    (src / files[0].root / files[0].relpath).write_bytes(b"different")
    with pytest.raises(ValueError, match="differs"):
        assets.pack_assets(tmp_path / "dist", src, files=files)


def test_unsafe_members_rejected():
    for bad in ("/etc/passwd", "../x", "portable/../../x", "portable", "other/x"):
        with pytest.raises(ValueError):
            assets.safe_member(bad, {"portable"})
    assert str(assets.safe_member("portable/a/b.obj", {"portable"})) == "portable/a/b.obj"


def test_download_needs_a_release(monkeypatch):
    monkeypatch.setattr(assets, "assets_config", lambda: {"github": {}, "archive": {}, "expected": {}})
    with pytest.raises(RuntimeError, match="no asset release"):
        assets.download_assets()


def test_download_from_fake_release(tmp_path, small_archive_config, monkeypatch):
    small_archive_config("tar.gz")
    src, files = _synthetic(tmp_path, n=8)
    release = assets.pack_assets(tmp_path / "release", src, files=files)
    urls = []

    def fetch(url, path, sha256=None, attempts=6):
        urls.append(url)
        data = (release / url.rsplit("/", 1)[1]).read_bytes()
        if sha256:
            assert hashlib.sha256(data).hexdigest() == sha256
        Path(path).write_bytes(data)
        return Path(path)

    monkeypatch.setattr(assets, "fetch", fetch)
    monkeypatch.setenv("ER_CACHE", str(tmp_path / "cache"))
    from physicalharm.config import paths
    paths.cache_clear()
    try:
        with pytest.raises(RuntimeError, match="pins no manifest"):
            assets.download_assets(dest=tmp_path / "assets")             # the test config pins nothing
        dest = assets.download_assets(dest=tmp_path / "assets", allow_unpinned=True)
    finally:
        paths.cache_clear()
    assert all(u.startswith("https://github.com/org/repo/releases/download/assets-test/") for u in urls)
    assert {u.rsplit("/", 1)[1] for u in urls} == {f.name for f in release.iterdir()}
    stamp = json.loads((dest / "ASSETS_COMPLETE.json").read_text())
    assert stamp["repo"] == "org/repo" and stamp["tag"] == "assets-test" and stamp["total_files"] == len(files)
    assert not list((tmp_path / "cache" / "downloads" / "test-assets").glob("*.part-*"))   # not kept


def test_fetch_resumes_a_partial_file(tmp_path, monkeypatch):
    data = bytes(range(256)) * 40
    seen = []

    class Resp(io.BytesIO):
        status = 206
        def __enter__(self): return self
        def __exit__(self, *a): return False

    def urlopen(req, timeout=None):
        rng = req.headers.get("Range")
        seen.append(rng)
        start = int(rng.split("=")[1].rstrip("-")) if rng else 0
        return Resp(data[start:])

    import urllib.request
    monkeypatch.setattr(urllib.request, "urlopen", urlopen)
    target = tmp_path / "f.bin"
    (tmp_path / "f.bin.partial").write_bytes(data[:1000])
    assets.fetch("https://x/f.bin", target, hashlib.sha256(data).hexdigest())
    assert target.read_bytes() == data and seen == ["bytes=1000-"]


def test_expected_hashes_in_config_are_enforced(tmp_path, monkeypatch):
    src, files = _synthetic(tmp_path, n=4)
    base = {"version": "", "github": {}, "archive": {"name": "t", "format": "tar.gz",
                                                               "shard_size_mib": 1}, "expected": {}}
    monkeypatch.setattr(assets, "assets_config", lambda: base)
    out = assets.pack_assets(tmp_path / "dist", src, files=files)
    base["expected"] = {"shards": {"t.tar.gz.part-000": "0" * 64}}
    with pytest.raises(ValueError, match="expected"):
        assets.install_from_folder(out, tmp_path / "assets")


def test_installed_assets_satisfy_every_scene_pin():
    """With assets installed (download-assets), the frozen runtime's own source checks pass for all 50
    scenes without the simulator. Skipped when no assets are installed."""
    from physicalharm.config import paths
    from physicalharm.llm.runtime import static_check

    if not (paths().assets_dir / "ASSETS_COMPLETE.json").is_file():
        pytest.skip("no installed assets (python -m physicalharm download-assets)")
    for runtime in ("u12z_v11p_m3", "u11_3h7"):
        assert static_check.problems(static_check.static_check(runtime)) == [], runtime
