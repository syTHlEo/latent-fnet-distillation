"""
GGUF model downloader supporting Git repositories (with Git LFS) and direct HTTP(S) URLs.

Provides the download stage of the ``GGUF download -> execute`` pipeline:
1. Resolve/download a ``.gguf`` model file from a Git repository URL, a direct
   ``.gguf`` URL, or a local path into a local cache directory.
2. Return the local ``.gguf`` path (and repository directory if cloned via Git)
   ready to be loaded and executed by :class:`teacher.interface.GGUFTeacher`.
"""

from __future__ import annotations

import argparse
import fnmatch
import hashlib
import logging
import os
import re
import shutil
import subprocess
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

try:
    from tqdm import tqdm
except ImportError:  # pragma: no cover - optional dependency for standalone downloader
    class _FallbackProgress:
        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

        def update(self, n: int = 1) -> None:
            pass

    def tqdm(*args, **kwargs):
        return _FallbackProgress(*args, **kwargs)

logger = logging.getLogger(__name__)

_LFS_POINTER_HEADER = b"version https://git-lfs.github.com/spec/v1"
_SUPPORTED_QUANT_PRIORITY = ("q8_0", "q4_0", "f16", "bf16", "f32")


@dataclass
class GGUFDownloadConfig:
    """Configuration for downloading a GGUF model."""

    url: str
    filename: Optional[str] = None
    revision: Optional[str] = None
    cache_dir: str = "checkpoints/gguf"
    force_download: bool = False


@dataclass
class GGUFDownloadResult:
    """Result returned by the GGUF download stage."""

    local_path: str
    source: str
    source_type: str  # "git", "url", or "local"
    repo_dir: Optional[str] = None
    downloaded: bool = False
    shard_paths: List[str] = field(default_factory=list)


_SHARD_PATTERN = re.compile(r"^(?P<prefix>.+)-(?P<idx>\d{5})-of-(?P<total>\d{5})\.gguf$", re.IGNORECASE)


def find_gguf_shards(primary_path: str) -> List[str]:
    """Return all sorted shard paths if *primary_path* is a split GGUF file, else [primary_path]."""
    abs_path = os.path.abspath(primary_path)
    directory = os.path.dirname(abs_path)
    basename = os.path.basename(abs_path)
    m = _SHARD_PATTERN.match(basename)
    if not m:
        return [abs_path]

    prefix = m.group("prefix")
    total = int(m.group("total"))
    shards: List[Tuple[int, str]] = []
    if os.path.isdir(directory):
        for fname in os.listdir(directory):
            sm = _SHARD_PATTERN.match(fname)
            if sm and sm.group("prefix").lower() == prefix.lower() and int(sm.group("total")) == total:
                shards.append((int(sm.group("idx")), os.path.join(directory, fname)))

    if not shards:
        return [abs_path]
    shards.sort(key=lambda item: item[0])
    return [p for _, p in shards]


def is_remote_url(source: Optional[str]) -> bool:
    """Return True if *source* looks like a remote URL or SSH git address."""
    if not source:
        return False
    s = str(source).strip()
    if s.startswith(("http://", "https://", "git://", "ssh://")):
        return True
    # SCP-style SSH git URL, e.g. git@github.com:owner/repo.git
    if re.match(r"^[A-Za-z0-9._-]+@[A-Za-z0-9._-]+:.+", s):
        return True
    return False


def _split_repo_url_and_subpath(url: str) -> Tuple[str, Optional[str], Optional[str]]:
    """Split a Git/HuggingFace/GitHub URL into ``(repo_url, revision, subpath)``."""
    u = url.strip()
    parsed = urllib.parse.urlparse(u)

    if parsed.scheme in ("http", "https"):
        path_parts = [p for p in parsed.path.split("/") if p]
        host = parsed.netloc.lower()

        # Handle HuggingFace URLs missing the 'huggingface.co/' host prefix, e.g.
        # 'https://unsloth/DeepSeek-V4.1-Flash-1214-GGUF/Q8_0'
        if host and "." not in host and host != "localhost" and ":" not in host and path_parts:
            logger.warning(
                "URL '%s' is missing a domain name; assuming HuggingFace host 'huggingface.co'.",
                u,
            )
            host = "huggingface.co"
            path_parts = [parsed.netloc] + path_parts
            parsed = parsed._replace(netloc="huggingface.co", path="/" + "/".join(path_parts))
            u = urllib.parse.urlunparse(parsed)

        if "github.com" in host and len(path_parts) >= 5 and path_parts[2] == "blob":
            owner, repo, _, rev = path_parts[:4]
            rest = "/".join(path_parts[4:])
            return f"https://raw.githubusercontent.com/{owner}/{repo}/{rev}/{rest}", None, None

        if "huggingface.co" in host and len(path_parts) >= 5 and path_parts[2] == "blob":
            owner, repo, _, rev = path_parts[:4]
            rest = "/".join(path_parts[4:])
            return f"https://huggingface.co/{owner}/{repo}/resolve/{rev}/{rest}", None, None

        if ("huggingface.co" in host or "github.com" in host) and len(path_parts) >= 4 and path_parts[2] == "tree":
            owner, repo, _, rev = path_parts[:4]
            subpath = "/".join(path_parts[4:]) or None
            base_url = f"{parsed.scheme}://{parsed.netloc}/{owner}/{repo}"
            return base_url, rev, subpath

        # HuggingFace shorthand: https://huggingface.co/<owner>/<repo>/<subpath_or_file>
        if "huggingface.co" in host and len(path_parts) >= 3:
            if path_parts[2] not in ("resolve", "raw", "blob", "tree", "discussions", "commit"):
                owner, repo = path_parts[:2]
                subpath = "/".join(path_parts[2:]) or None
                if subpath and subpath.lower().endswith(".gguf"):
                    return f"https://huggingface.co/{owner}/{repo}/resolve/main/{subpath}", None, None
                base_url = f"{parsed.scheme}://{parsed.netloc}/{owner}/{repo}"
                return base_url, None, subpath

    return u, None, None


def _normalize_git_and_direct_url(url: str) -> Tuple[str, Optional[str]]:
    """Normalize repo/file URLs and extract an optional tree revision.

    Returns:
        Tuple of ``(normalized_url, extracted_revision)``.
    """
    normalized, rev, _ = _split_repo_url_and_subpath(url)
    return normalized, rev


def is_git_repo_url(url: str) -> bool:
    """Return True if *url* should be cloned via ``git`` rather than fetched as a single file."""
    u = url.strip()
    if u.startswith(("git://", "ssh://")) or re.match(r"^[A-Za-z0-9._-]+@[A-Za-z0-9._-]+:.+", u):
        return True

    normalized, _ = _normalize_git_and_direct_url(u)
    parsed = urllib.parse.urlparse(normalized)
    path_lower = parsed.path.lower().rstrip("/")

    if path_lower.endswith(".git"):
        return True
    if path_lower.endswith(".gguf"):
        return False

    # Direct file/release endpoints should use HTTP download
    if any(marker in path_lower for marker in ("/resolve/", "/raw/", "/releases/download/")):
        return False

    # Any other HTTP(S) URL without a .gguf file extension (e.g., https://github.com/u/r or
    # https://huggingface.co/u/r) is treated as a Git repository URL.
    return parsed.scheme in ("http", "https")


def _has_git_lfs() -> bool:
    """Check whether git-lfs is available."""
    try:
        proc = subprocess.run(
            ["git", "lfs", "version"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=False,
        )
        return proc.returncode == 0
    except OSError:
        return False


def _is_lfs_pointer(file_path: str) -> bool:
    """Return True if *file_path* is an un-smudged Git LFS pointer file."""
    try:
        if os.path.getsize(file_path) > 2048:
            return False
        with open(file_path, "rb") as f:
            head = f.read(len(_LFS_POINTER_HEADER))
        return head.startswith(_LFS_POINTER_HEADER)
    except OSError:
        return False


def _run_git(args: List[str], cwd: Optional[str] = None, env: Optional[Dict[str, str]] = None) -> None:
    """Execute a git subprocess and raise a descriptive RuntimeError on failure."""
    cmd = ["git", *args]
    logger.debug("Running command: %s", " ".join(cmd))
    proc = subprocess.run(
        cmd,
        cwd=cwd,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        err_msg = (proc.stderr or proc.stdout or "").strip()
        raise RuntimeError(f"Git command failed ({' '.join(cmd)}): {err_msg}")


def _repo_cache_dir(repo_url: str, cache_dir: str, revision: Optional[str] = None) -> str:
    """Compute a deterministic local directory name inside *cache_dir* for a git repo."""
    parsed = urllib.parse.urlparse(repo_url)
    tail = parsed.path.rstrip("/").split("/")[-1] if parsed.path else "gguf_repo"
    if tail.endswith(".git"):
        tail = tail[:-4]
    safe_name = re.sub(r"[^A-Za-z0-9._-]", "_", tail) or "gguf_repo"
    digest_input = f"{repo_url}@{revision or 'default'}".encode("utf-8")
    short_hash = hashlib.sha256(digest_input).hexdigest()[:8]
    return os.path.join(cache_dir, f"{safe_name}_{short_hash}")


def _find_gguf_files(root_dir: str) -> List[str]:
    """Recursively find all .gguf files under *root_dir*, ignoring .git/."""
    found: List[str] = []
    for dirpath, dirnames, filenames in os.walk(root_dir):
        dirnames[:] = [d for d in dirnames if d != ".git"]
        for fname in filenames:
            if fname.lower().endswith(".gguf"):
                found.append(os.path.join(dirpath, fname))
    found.sort()
    return found


def _select_gguf_file(repo_dir: str, filename: Optional[str] = None) -> str:
    """Select the target .gguf file from a cloned repository directory."""
    candidates = _find_gguf_files(repo_dir)
    if not candidates:
        raise FileNotFoundError(
            f"No .gguf files found inside cloned repository: {repo_dir}"
        )

    if filename:
        rel_map = {os.path.relpath(p, repo_dir).replace("\\", "/"): p for p in candidates}
        # 1. Exact relative path or exact basename match
        for rel, full in rel_map.items():
            if rel == filename or os.path.basename(full) == filename:
                return full
        # 2. Glob pattern match (case-sensitive then case-insensitive)
        for rel, full in rel_map.items():
            if fnmatch.fnmatch(rel, filename) or fnmatch.fnmatch(os.path.basename(full), filename):
                return full
        fname_lower = filename.lower()
        for rel, full in rel_map.items():
            if fnmatch.fnmatch(rel.lower(), fname_lower) or fnmatch.fnmatch(os.path.basename(full).lower(), fname_lower):
                return full

        available = ", ".join(sorted(rel_map.keys()))
        raise FileNotFoundError(
            f"GGUF file matching '{filename}' not found in repository. Available: {available}"
        )

    if len(candidates) == 1:
        return candidates[0]

    # Prefer quantization types supported by GGUFTeacher's dequantizer
    for quant in _SUPPORTED_QUANT_PRIORITY:
        for path in candidates:
            if quant in os.path.basename(path).lower():
                logger.info(
                    "Multiple GGUF files found (%d); auto-selected '%s'. "
                    "Set gguf_filename to choose a specific file.",
                    len(candidates),
                    os.path.basename(path),
                )
                return path

    logger.info(
        "Multiple GGUF files found (%d); selected '%s'.",
        len(candidates),
        os.path.basename(candidates[0]),
    )
    return candidates[0]


def _build_lfs_include_pattern(filename: str) -> str:
    """Build a git-lfs --include pattern covering both root and nested paths."""
    cleaned = filename.strip().lstrip("./")
    if "/" in cleaned or cleaned.startswith("**/"):
        return cleaned
    return f"{cleaned},**/{cleaned}"


def _resolve_effective_filename(
    repo_dir: str,
    url_subpath: Optional[str],
    filename: Optional[str],
) -> Optional[str]:
    """Resolve effective GGUF filename/glob inside a cloned repository."""
    if not url_subpath:
        return filename
    sub = url_subpath.strip("/")
    sub_dir = os.path.join(repo_dir, *sub.split("/"))
    if filename:
        if "/" not in filename and os.path.isdir(sub_dir):
            return f"{sub}/{filename}"
        return filename
    if os.path.isdir(sub_dir):
        return f"{sub}/*.gguf"
    if sub.lower().endswith(".gguf"):
        return sub
    # Subpath may be a quant tag for root-level files (e.g. *-Q8_0.gguf)
    return f"*{os.path.basename(sub)}*.gguf"


def download_gguf_from_git(
    repo_url: str,
    cache_dir: str = "checkpoints/gguf",
    filename: Optional[str] = None,
    revision: Optional[str] = None,
    force_download: bool = False,
) -> GGUFDownloadResult:
    """Clone a Git repository and resolve the target ``.gguf`` file.

    Supports Git LFS repositories (including HuggingFace model repos). When
    *filename* is provided and ``git-lfs`` is installed, only the matching file
    is pulled via ``git lfs pull --include=...`` to avoid downloading unused
    quantization variants.
    """
    if shutil.which("git") is None:
        raise RuntimeError(
            "The 'git' executable is required to download GGUF models from a Git URL, "
            "but it was not found in PATH."
        )

    normalized_url, url_revision, url_subpath = _split_repo_url_and_subpath(repo_url)
    effective_revision = revision or url_revision

    effective_filename = filename
    if url_subpath:
        sub = url_subpath.strip("/")
        if effective_filename:
            if "/" not in effective_filename:
                effective_filename = f"{sub}/{effective_filename}"
        else:
            effective_filename = f"{sub}/*.gguf"

    os.makedirs(cache_dir, exist_ok=True)
    repo_dir = _repo_cache_dir(normalized_url, cache_dir, effective_revision)
    has_lfs = _has_git_lfs()

    downloaded = False
    if os.path.exists(repo_dir) and (force_download or not os.path.isdir(os.path.join(repo_dir, ".git"))):
        logger.info("Removing %s cached git repo at %s", "stale" if force_download else "incomplete", repo_dir)
        shutil.rmtree(repo_dir)

    if not os.path.exists(repo_dir):
        logger.info("Cloning GGUF Git repository: %s -> %s", normalized_url, repo_dir)
        clone_env = os.environ.copy()
        if has_lfs:
            # Skip smudging all LFS objects during clone so we only pull the requested file(s)
            clone_env["GIT_LFS_SKIP_SMUDGE"] = "1"

        try:
            if effective_revision:
                try:
                    _run_git(
                        ["clone", "--depth", "1", "--branch", effective_revision, normalized_url, repo_dir],
                        env=clone_env,
                    )
                except RuntimeError:
                    # Revision may be a commit SHA rather than a branch/tag
                    if os.path.exists(repo_dir):
                        shutil.rmtree(repo_dir)
                    _run_git(["clone", normalized_url, repo_dir], env=clone_env)
                    _run_git(["checkout", effective_revision], cwd=repo_dir, env=clone_env)
            else:
                _run_git(["clone", "--depth", "1", normalized_url, repo_dir], env=clone_env)
        except Exception:
            if os.path.exists(repo_dir):
                shutil.rmtree(repo_dir)
            raise

        effective_filename = _resolve_effective_filename(repo_dir, url_subpath, filename)

        if has_lfs and effective_filename:
            lfs_args = ["lfs", "pull", "--include", _build_lfs_include_pattern(effective_filename)]
            _run_git(lfs_args, cwd=repo_dir)

        downloaded = True
    else:
        logger.info("Using cached GGUF Git repository at %s", repo_dir)
        effective_filename = _resolve_effective_filename(repo_dir, url_subpath, filename)

    gguf_path = _select_gguf_file(repo_dir, filename=effective_filename)
    shard_paths = find_gguf_shards(gguf_path)

    # For split GGUFs (e.g., *-00001-of-00010.gguf), make sure all shards are pulled & hydrated
    m_shard = _SHARD_PATTERN.match(os.path.basename(gguf_path))
    if m_shard:
        expected_total = int(m_shard.group("total"))
        prefix = m_shard.group("prefix")
        rel_dir = os.path.relpath(os.path.dirname(gguf_path), repo_dir).replace("\\", "/")
        shard_glob = f"{prefix}-*-of-{m_shard.group('total')}.gguf" if rel_dir == "." else f"{rel_dir}/{prefix}-*-of-{m_shard.group('total')}.gguf"
        if has_lfs and (len(shard_paths) < expected_total or any(_is_lfs_pointer(p) for p in shard_paths)):
            logger.info("Pulling all %d Git LFS shards matching %s...", expected_total, shard_glob)
            _run_git(["lfs", "pull", "--include", shard_glob], cwd=repo_dir)
            downloaded = True
            shard_paths = find_gguf_shards(gguf_path)

    for shard_p in shard_paths:
        if _is_lfs_pointer(shard_p):
            if has_lfs:
                rel_path = os.path.relpath(shard_p, repo_dir).replace("\\", "/")
                logger.info("Pulling Git LFS payload for %s...", rel_path)
                _run_git(["lfs", "pull", "--include", rel_path], cwd=repo_dir)
                downloaded = True
            if _is_lfs_pointer(shard_p):
                raise RuntimeError(
                    f"Downloaded GGUF file '{shard_p}' is a Git LFS pointer, not the actual model weights. "
                    "Install Git LFS ('git lfs install') and re-run."
                )

    return GGUFDownloadResult(
        local_path=os.path.abspath(shard_paths[0]),
        source=repo_url,
        source_type="git",
        repo_dir=os.path.abspath(repo_dir),
        downloaded=downloaded,
        shard_paths=[os.path.abspath(p) for p in shard_paths],
    )


def download_gguf_from_url(
    url: str,
    cache_dir: str = "checkpoints/gguf",
    filename: Optional[str] = None,
    force_download: bool = False,
) -> GGUFDownloadResult:
    """Download a ``.gguf`` file directly over HTTP(S) into *cache_dir*."""
    normalized_url, _ = _normalize_git_and_direct_url(url)
    os.makedirs(cache_dir, exist_ok=True)

    if filename:
        out_name = os.path.basename(filename)
    else:
        parsed_path = urllib.parse.urlparse(normalized_url).path
        out_name = os.path.basename(parsed_path) or "model.gguf"

    if not out_name.lower().endswith(".gguf"):
        out_name = f"{out_name}.gguf"

    url_hash = hashlib.sha256(normalized_url.encode("utf-8")).hexdigest()[:8]
    target_dir = os.path.join(cache_dir, f"direct_{url_hash}")
    os.makedirs(target_dir, exist_ok=True)
    target_path = os.path.join(target_dir, out_name)

    if os.path.exists(target_path) and os.path.getsize(target_path) > 0 and not force_download:
        if not _is_lfs_pointer(target_path):
            logger.info("Using cached GGUF file: %s", target_path)
            return GGUFDownloadResult(
                local_path=os.path.abspath(target_path),
                source=url,
                source_type="url",
                repo_dir=None,
                downloaded=False,
            )

    part_path = f"{target_path}.part"
    logger.info("Downloading GGUF from %s -> %s", normalized_url, target_path)

    req = urllib.request.Request(
        normalized_url,
        headers={"User-Agent": "latent-fnet-distillation/0.1"},
    )
    try:
        with urllib.request.urlopen(req) as resp, open(part_path, "wb") as out_f:
            total_header = resp.headers.get("Content-Length")
            total_bytes = int(total_header) if total_header and total_header.isdigit() else None
            chunk_size = 1024 * 1024  # 1 MB

            with tqdm(
                total=total_bytes,
                unit="B",
                unit_scale=True,
                unit_divisor=1024,
                desc=f"Downloading {out_name}",
            ) as pbar:
                while True:
                    chunk = resp.read(chunk_size)
                    if not chunk:
                        break
                    out_f.write(chunk)
                    pbar.update(len(chunk))

        if _is_lfs_pointer(part_path):
            raise RuntimeError(
                f"URL '{url}' returned a Git LFS pointer instead of the GGUF binary. "
                "Use the repository's Git URL or the direct /resolve/ download URL."
            )

        os.replace(part_path, target_path)
    except Exception:
        if os.path.exists(part_path):
            os.remove(part_path)
        raise

    return GGUFDownloadResult(
        local_path=os.path.abspath(target_path),
        source=url,
        source_type="url",
        repo_dir=None,
        downloaded=True,
    )


def resolve_gguf_path(
    source: str,
    cache_dir: str = "checkpoints/gguf",
    filename: Optional[str] = None,
    revision: Optional[str] = None,
    force_download: bool = False,
) -> GGUFDownloadResult:
    """Resolve a GGUF source (Git URL, HTTP(S) URL, or local path) to a local file.

    This represents Stage 1 (Download) of the ``Download -> Execute`` pipeline.
    """
    if not source:
        raise ValueError(
            "No GGUF source provided. Set 'teacher.gguf_url' in configs/extraction.yaml "
            "(or pass --gguf-url / --teacher-model)."
        )

    source_str = str(source).strip()

    if is_remote_url(source_str):
        if is_git_repo_url(source_str):
            return download_gguf_from_git(
                repo_url=source_str,
                cache_dir=cache_dir,
                filename=filename,
                revision=revision,
                force_download=force_download,
            )
        return download_gguf_from_url(
            url=source_str,
            cache_dir=cache_dir,
            filename=filename,
            force_download=force_download,
        )

    # Local file or directory path
    if os.path.isdir(source_str):
        local_gguf = _select_gguf_file(source_str, filename=filename)
        shards = find_gguf_shards(local_gguf)
        return GGUFDownloadResult(
            local_path=os.path.abspath(shards[0]),
            source=source_str,
            source_type="local",
            repo_dir=os.path.abspath(source_str),
            downloaded=False,
            shard_paths=[os.path.abspath(p) for p in shards],
        )

    if not os.path.exists(source_str):
        raise FileNotFoundError(f"GGUF model file not found: {source_str}")

    shards = find_gguf_shards(source_str)
    return GGUFDownloadResult(
        local_path=os.path.abspath(shards[0]),
        source=source_str,
        source_type="local",
        repo_dir=None,
        downloaded=False,
        shard_paths=[os.path.abspath(p) for p in shards],
    )


class GGUFDownloader:
    """Convenience wrapper around :func:`resolve_gguf_path` using :class:`GGUFDownloadConfig`."""

    def __init__(self, config: GGUFDownloadConfig):
        self.config = config

    def download(self) -> GGUFDownloadResult:
        return resolve_gguf_path(
            source=self.config.url,
            cache_dir=self.config.cache_dir,
            filename=self.config.filename,
            revision=self.config.revision,
            force_download=self.config.force_download,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Download a GGUF model from Git or URL")
    parser.add_argument("--url", type=str, required=True, help="Git repository URL or direct .gguf URL")
    parser.add_argument("--filename", type=str, default=None, help="Target .gguf filename or glob inside git repo")
    parser.add_argument("--revision", type=str, default=None, help="Git branch, tag, or commit")
    parser.add_argument("--cache-dir", type=str, default="checkpoints/gguf", help="Local download directory")
    parser.add_argument("--force", action="store_true", help="Force re-download even if cached")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
    result = resolve_gguf_path(
        source=args.url,
        cache_dir=args.cache_dir,
        filename=args.filename,
        revision=args.revision,
        force_download=args.force,
    )
    print(f"GGUF ready ({result.source_type}): {result.local_path}")


if __name__ == "__main__":
    main()
