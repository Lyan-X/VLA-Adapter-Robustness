"""Lossless checkpoint storage to the authorized D drive through SSH."""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import struct
import subprocess
import time

from checkpoint_delta import BLOCK, decode_file, memfd, sha, xor

MAGIC = b"VLA03S1\n"


def write_all(out, data):
    view = memoryview(data)
    while view:
        n = out.write(view)
        if not n:
            raise BrokenPipeError("checkpoint stream closed")
        view = view[n:]


def encode(source, base, fd):
    h = hashlib.sha256()
    size = 0
    with Path(source).open("rb") as src, Path(base).open("rb") as old, os.fdopen(os.dup(fd), "wb") as out:
        proc = subprocess.Popen(["zstd", "-q", "-3", "-T1", "-c"], stdin=subprocess.PIPE, stdout=out)
        try:
            while True:
                a, b = src.read(BLOCK), old.read(BLOCK)
                if not a and not b:
                    break
                h.update(a); size += len(a)
                proc.stdin.write(xor(a, b))
            proc.stdin.close()
            assert proc.wait() == 0
        except BaseException:
            proc.kill(); proc.wait(); raise
    return size, h.hexdigest()


class Discard:
    def write(self, data):
        return len(data)


class Stage:
    def __init__(self, root, step):
        self.root, self.step = Path(root), step
        self.fds, self.links, self.lock = [], [], None

    def __enter__(self):
        self.lock = Path(os.environ["VLA_DELTA_LOCK"]).open("a")
        fcntl.flock(self.lock, fcntl.LOCK_EX)
        v = os.statvfs(self.root.parent)
        if v.f_bavail * v.f_frsize < 128 << 20:
            raise RuntimeError("Insufficient space for checkpoint metadata and logs")
        self.root.mkdir(exist_ok=False)
        (self.root / "lora_adapter").mkdir()
        for name in ["lora_adapter/adapter_model.safetensors",
                     f"action_head--{self.step}_checkpoint.pt", "resume_state.pt.tmp"]:
            fd = memfd("goal03_raw"); self.fds.append(fd)
            p = self.root / name; p.symlink_to(f"/proc/self/fd/{fd}"); self.links.append(p)
        return self

    def __exit__(self, typ, value, tb):
        try:
            if typ is None:
                self.commit()
        finally:
            for p in self.links + [self.root / "resume_state.pt"]:
                if p.is_symlink() and (os.readlink(p).startswith("/proc/self/fd/") or os.readlink(p).startswith(f"/proc/{os.getpid()}/fd/")):
                    p.unlink()
            for fd in self.fds:
                os.close(fd)
            if self.lock:
                self.lock.close()
        return False

    def commit(self):
        source_manifest = Path(os.environ["VLA_DELTA_BASE_MANIFEST"])
        baseline = json.loads(source_manifest.read_text(encoding="utf-8"))
        base = Path(baseline["checkpoint"])
        hashes = {x["name"]: x["sha256"] for x in baseline["files"]}
        raw = [self.root / "lora_adapter/adapter_model.safetensors",
               self.root / f"action_head--{self.step}_checkpoint.pt", self.root / "resume_state.pt"]
        base_names = ["lora_adapter/adapter_model.safetensors", "action_head--5000_checkpoint.pt", "resume_state.pt"]
        entries = {}
        for target, base_name in zip(raw, base_names):
            ref = base / base_name
            assert sha(ref) == hashes[base_name]
            rel = target.relative_to(self.root).as_posix()
            encoded = rel + ".xor.zst"
            fd = memfd("goal03_compressed"); self.fds.append(fd)
            n, digest = encode(target, ref, fd)
            p = self.root / encoded
            p.symlink_to(f"/proc/{os.getpid()}/fd/{fd}"); self.links.append(p)
            entry = {"base_path": str(ref), "base_sha256": hashes[base_name],
                     "delta_path": encoded, "delta_sha256": sha(p), "size": n, "sha256": digest}
            decode_file(entry, self.root, output=Discard())
            entries[rel] = entry
        plain = {}
        for p in self.root.rglob("*"):
            if p.is_file() and not p.is_symlink():
                plain[p.relative_to(self.root).as_posix()] = sha(p)
        doc = {"format": "goal03-xor-zstd-v1", "base_checkpoint": str(base),
               "base_manifest_sha256": sha(source_manifest), "entries": entries, "plain_files": plain,
               "storage": "streamed delta checkpoint, hydrated from local cache for loading"}
        with (self.root / "delta_manifest.json").open("x", encoding="utf-8") as f:
            json.dump(doc, f, indent=2, ensure_ascii=False); f.write("\n")
        excluded = set(raw)
        files = []
        for p in sorted(self.root.rglob("*")):
            if p.is_file() and p not in excluded:
                files.append({"name": p.relative_to(self.root).as_posix(),
                              "size": p.stat().st_size, "sha256": sha(p)})
        header = json.dumps({"step": self.step, "checkpoint_name": self.root.name,
                             "files": files}, separators=(",", ":")).encode()
        prefix = MAGIC + struct.pack("!Q", len(header)) + header
        h = hashlib.sha256(prefix)
        with open(os.environ["VLA_STREAM_FD"], "wb", buffering=0) as out:
            write_all(out, prefix)
            for item in files:
                with (self.root / item["name"]).open("rb") as f:
                    for b in iter(lambda: f.read(BLOCK), b""):
                        write_all(out, b); h.update(b)
        ack = Path(os.environ["VLA_STREAM_RUN"]) / f"stream_ack_{self.step}.sha256"
        deadline = time.monotonic() + 600
        while not ack.is_file() and time.monotonic() < deadline:
            time.sleep(1)
        assert ack.is_file() and ack.read_text().strip() == h.hexdigest(), "D-drive receipt missing or mismatched"
        with (self.root / "stream_receipt.json").open("x", encoding="utf-8") as f:
            json.dump({"status": "PASS", "frame_sha256": h.hexdigest(), "step": self.step,
                       "storage": "D-drive cache", "ack": str(ack)}, f, indent=2); f.write("\n")
