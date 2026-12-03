"""Pinned downloads and restrictive extraction. No model-supplied Python runs."""
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import subprocess
import tarfile
import tempfile

LOCK = json.loads((Path(__file__).parent / "config" / "sources.lock.json").read_text())
QWEN = LOCK["qwen_code"]
INSTALL_ROOT = Path.home() / ".local" / "share" / "qwen-optimization-m4"


def model_digest(model):
    record = LOCK["models"].get(model)
    if not record or not re.fullmatch(r"sha256:[0-9a-f]{64}", record["manifest_digest"]):
        raise ValueError("Model is absent from the source lock or has an invalid digest")
    return record["manifest_digest"]


def pinned_model_ref(model):
    return "docker.io/" + model.rsplit(":", 1)[0] + "@" + model_digest(model)


def verify_model_identity(payload, model):
    # DMR's default inspect JSON id is the SHA256 of the OCI manifest.
    # /v1/models id and owned_by are NOT identity/provenance evidence.
    if not isinstance(payload, dict) or payload.get("id") != model_digest(model):
        raise RuntimeError(f"Model identity mismatch for {model}; refusing inference. "
                           "Review the source lock and installed artifact before retrying.")


def qwen_directory():
    return INSTALL_ROOT / ("qwen-code-" + QWEN["version"])


def reject_symlink_path(path):
    if any(p.is_symlink() for p in (path, *path.parents)):
        raise ValueError("Managed installation path must not contain symlinks")


def validate_layout(root):
    reject_symlink_path(root)
    for relative in ("manifest.json", "bin/qwen", "node/bin/node", "lib/cli-entry.js"):
        path = root / relative
        reject_symlink_path(path)
        if not path.is_file():
            raise RuntimeError("Incomplete managed Qwen Code installation")
    manifest = json.loads((root / "manifest.json").read_text())
    if (manifest.get("version") != QWEN["version"] or
            manifest.get("target") != QWEN["target"] or
            manifest.get("runtime") != "node"):
        raise RuntimeError("Qwen Code archive manifest does not match the pinned release")
    if not all(os.access(root / p, os.X_OK) for p in ("bin/qwen", "node/bin/node")):
        raise RuntimeError("Qwen Code archive is missing executable permissions")


def managed_qwen():
    root = qwen_directory()
    if root.exists() or root.is_symlink():
        validate_layout(root)
        return str(root / "bin" / "qwen")
    return None


def verify_archive(path, expected_hash, expected_size):
    if path.stat().st_size != expected_size:
        raise RuntimeError("Qwen Code archive size mismatch; nothing will be executed")
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    if digest.hexdigest() != expected_hash:
        raise RuntimeError("Qwen Code SHA256 mismatch; nothing will be executed")


def extract_archive(archive, destination):
    """Extract regular files/directories only into a new private staging directory."""
    with tarfile.open(archive, "r:gz") as tar:
        members = tar.getmembers()
        if len(members) > 50000 or sum(m.size for m in members) > 2 * 1024**3:
            raise ValueError("Archive exceeds extraction limits")
        seen = set()
        for member in members:
            name = PurePosixPath(member.name)
            if (name.is_absolute() or ".." in name.parts or not name.parts or
                    name.parts[0] != "qwen-code" or name in seen or
                    not (member.isdir() or member.isfile())):
                raise ValueError("Unsafe archive path, link, duplicate or special file")
            seen.add(name)
        for member in members:
            target = destination / member.name
            if member.isdir():
                target.mkdir(mode=0o700, parents=True, exist_ok=True)
            else:
                target.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
                with tar.extractfile(member) as source, target.open("xb") as output:
                    shutil.copyfileobj(source, output)
                target.chmod(0o700 if member.mode & 0o111 else 0o600)


def install_qwen():
    existing = managed_qwen()
    if existing:
        return existing
    reject_symlink_path(INSTALL_ROOT)
    INSTALL_ROOT.mkdir(mode=0o700, parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".install-", dir=INSTALL_ROOT) as staging:
        stage = Path(staging)
        archive = stage / "qwen.tar.gz"
        subprocess.run([
            "curl", "--fail", "--silent", "--show-error", "--location",
            "--proto", "=https", "--proto-redir", "=https",
            "--connect-timeout", "20", "--max-time", "600",
            "--max-filesize", str(QWEN["size"]), "--output", str(archive), QWEN["url"],
        ], check=True, timeout=610)
        verify_archive(archive, QWEN["sha256"], QWEN["size"])
        extract_archive(archive, stage)
        source = stage / "qwen-code"
        validate_layout(source)
        # Never replace an existing installation or unrelated global qwen binary.
        destination = qwen_directory()
        reject_symlink_path(destination)
        if destination.exists():
            raise RuntimeError("Another installation appeared during setup; retry")
        source.rename(destination)
    return managed_qwen()
