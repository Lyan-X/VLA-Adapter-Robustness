"""Verify the candidate's released file hashes without third party packages."""
import argparse
import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "RELEASE_MANIFEST.sha256"


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--strict", action="store_true", help="Reject extra files outside .git")
    a = p.parse_args()
    expected = {}
    for line in MANIFEST.read_text(encoding="utf-8").splitlines():
        digest, name = line.split("  ", 1)
        relative = Path(name)
        path = (ROOT / relative).resolve()
        if relative.is_absolute() or ".." in relative.parts or ROOT not in path.parents or name in expected:
            raise ValueError("Invalid manifest entry: " + name)
        if not path.is_file() or sha(path) != digest:
            raise ValueError("Checksum mismatch: " + name)
        expected[name] = digest
    if not expected:
        raise ValueError("Empty release manifest")
    if a.strict:
        actual = {p.relative_to(ROOT).as_posix() for p in ROOT.rglob("*")
                  if p.is_file() and ".git" not in p.relative_to(ROOT).parts and p != MANIFEST}
        if actual != set(expected):
            raise ValueError("Unexpected or missing files: " + str(sorted(actual ^ set(expected))))
    print("PASS:", len(expected), "file hashes")


if __name__ == "__main__":
    main()
