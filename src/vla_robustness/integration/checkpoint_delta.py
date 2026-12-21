"""Lossless checkpoint deltas against an immutable, verified 5k checkpoint."""
import atexit
import ctypes
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import numpy as np

BLOCK = 8 << 20
_HANDLES = []
_VIRTUAL = []


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(BLOCK), b""):
            h.update(b)
    return h.hexdigest()


def memfd(name):
    lib = ctypes.CDLL(None, use_errno=True)
    fn = lib.memfd_create
    fn.argtypes = [ctypes.c_char_p, ctypes.c_uint]
    fn.restype = ctypes.c_int
    fd = fn(name.encode(), 0)
    if fd < 0:
        raise OSError(ctypes.get_errno(), "memfd_create")
    return fd


def xor(a, b):
    n = max(len(a), len(b))
    return np.bitwise_xor(np.frombuffer(a.ljust(n, b"\0"), dtype=np.uint8),
                          np.frombuffer(b.ljust(n, b"\0"), dtype=np.uint8)).tobytes()


def encode_file(source, base, dest):
    h = hashlib.sha256()
    size = 0
    with Path(source).open("rb") as src, Path(base).open("rb") as old, Path(dest).open("xb") as out:
        proc = subprocess.Popen(["zstd", "-q", "-3", "-T1", "-c"], stdin=subprocess.PIPE, stdout=out)
        try:
            while True:
                a, b = src.read(BLOCK), old.read(BLOCK)
                if not a and not b:
                    break
                h.update(a)
                size += len(a)
                proc.stdin.write(xor(a, b))
            proc.stdin.close()
            if proc.wait() != 0:
                raise RuntimeError("zstd encoding failed")
        except BaseException:
            proc.kill()
            proc.wait()
            raise
    return size, h.hexdigest()


def decode_file(entry, physical_root, output=None):
    base = Path(entry["base_path"])
    delta = Path(physical_root) / entry["delta_path"]
    assert sha(base) == entry["base_sha256"], base
    assert sha(delta) == entry["delta_sha256"], delta
    h = hashlib.sha256()
    remaining = entry["size"]
    with base.open("rb") as old:
        proc = subprocess.Popen(["zstd", "-q", "-d", "-f", "-c", str(delta)], stdout=subprocess.PIPE)
        try:
            for block in iter(lambda: proc.stdout.read(BLOCK), b""):
                ref = old.read(len(block))
                if entry.get("codec") == "xor-shuffle4-zstd-v1":
                    n = len(block) // 4 * 4
                    block = (np.frombuffer(block[:n], np.uint8).reshape(4, -1).T.copy().tobytes()
                             + block[n:])
                elif entry.get("codec", "xor-zstd-v1") != "xor-zstd-v1":
                    raise ValueError("Unsupported checkpoint codec")
                data = xor(block, ref)[:remaining]
                h.update(data)
                if output is not None:
                    output.write(data)
                remaining -= len(data)
            assert proc.wait() == 0 and remaining == 0
        except BaseException:
            proc.kill()
            proc.wait()
            raise
    assert h.hexdigest() == entry["sha256"], entry["delta_path"]


class Stage:
    def __init__(self, root, step):
        self.root, self.step = Path(root), step
        self.fds = []
        self.lock = None

    def __enter__(self):
        lockpath = Path(os.environ["VLA_DELTA_LOCK"])
        self.lock = lockpath.open("a")
        fcntl.flock(self.lock, fcntl.LOCK_EX)
        v = os.statvfs(self.root.parent)
        available = v.f_bavail * v.f_frsize
        if available < (2 << 30) + (1 << 30):
            self.lock.close()
            raise RuntimeError(f"Insufficient disk for a lossless checkpoint: {available}")
        if self.root.exists():
            raise FileExistsError(self.root)
        self.root.mkdir()
        (self.root / "lora_adapter").mkdir()
        names = ["lora_adapter/adapter_model.safetensors",
                 f"action_head--{self.step}_checkpoint.pt", "resume_state.pt.tmp"]
        for name in names:
            fd = memfd("goal03_checkpoint")
            self.fds.append(fd)
            (self.root / name).symlink_to(f"/proc/self/fd/{fd}")
        return self

    def __exit__(self, typ, value, tb):
        try:
            if typ is None:
                self.commit()
        finally:
            for fd in self.fds:
                os.close(fd)
            if self.lock:
                self.lock.close()
        return False

    def commit(self):
        source_manifest = Path(os.environ["VLA_DELTA_BASE_MANIFEST"])
        baseline = json.loads(source_manifest.read_text(encoding="utf-8"))
        base = Path(baseline["checkpoint"])
        base_hashes = {x["name"]: x["sha256"] for x in baseline["files"]}
        virtual = [self.root / "lora_adapter/adapter_model.safetensors",
                   self.root / f"action_head--{self.step}_checkpoint.pt", self.root / "resume_state.pt"]
        base_names = ["lora_adapter/adapter_model.safetensors", f"action_head--5000_checkpoint.pt", "resume_state.pt"]
        entries = {}
        for target, base_name in zip(virtual, base_names):
            assert target.is_symlink() and target.stat().st_size > 0
            ref = base / base_name
            assert sha(ref) == base_hashes[base_name]
            rel = target.relative_to(self.root).as_posix()
            encoded = rel + ".xor.zst"
            n, digest = encode_file(target, ref, self.root / encoded)
            entry = {"base_path": str(ref), "base_sha256": base_hashes[base_name],
                     "delta_path": encoded, "delta_sha256": sha(self.root / encoded),
                     "size": n, "sha256": digest}
            decode_file(entry, self.root)
            entries[rel] = entry
        plain = {}
        for p in self.root.rglob("*"):
            if not p.is_file() or p.is_symlink() or p.name.endswith(".xor.zst"):
                continue
            plain[p.relative_to(self.root).as_posix()] = sha(p)
        doc = {"format": "goal03-xor-zstd-v1", "base_checkpoint": str(base),
               "base_manifest_sha256": sha(source_manifest), "entries": entries, "plain_files": plain}
        with (self.root / "delta_manifest.json").open("x", encoding="utf-8") as f:
            json.dump(doc, f, indent=2, ensure_ascii=False)
            f.write("\n")
            f.flush()
            os.fsync(f.fileno())
        # Only the transient symlinks created by this Stage are removed.
        for p in virtual:
            assert p.is_symlink() and os.readlink(p).startswith("/proc/self/fd/")
            p.unlink()


def materialize(root):
    root = Path(root)
    doc = json.loads((root / "delta_manifest.json").read_text(encoding="utf-8"))
    assert doc["format"] == "goal03-xor-zstd-v1"
    dst = Path(tempfile.mkdtemp(prefix="goal03_virtual_", dir=os.environ["TMPDIR"]))
    _VIRTUAL.append(dst)
    logical = {}
    for name, digest in doc["plain_files"].items():
        rel = Path(name)
        assert not rel.is_absolute() and ".." not in rel.parts
        src = root / rel
        assert sha(src) == digest, src
        dest = dst / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        os.link(src, dest)
        logical[name] = digest
    for name, entry in doc["entries"].items():
        rel = Path(name)
        assert not rel.is_absolute() and ".." not in rel.parts
        fd = memfd("goal03_materialized")
        _HANDLES.append(fd)
        with os.fdopen(os.dup(fd), "wb") as out:
            decode_file(entry, root, out)
        os.lseek(fd, 0, os.SEEK_SET)
        dest = dst / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.symlink_to(f"/proc/self/fd/{fd}")
        logical[name] = entry["sha256"]
    with (dst / "checksums.sha256").open("x", encoding="utf-8", newline="\n") as f:
        for name, digest in sorted(logical.items()):
            f.write(f"{digest}  {name}\n")
    (dst / "VIRTUAL_DELTA.json").write_text(json.dumps({"source": str(root)}), encoding="utf-8")
    return dst


@atexit.register
def cleanup():
    for fd in _HANDLES:
        try:
            os.close(fd)
        except OSError:
            pass
    for p in _VIRTUAL:
        shutil.rmtree(p, ignore_errors=True)
