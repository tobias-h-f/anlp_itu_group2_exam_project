"""Who/what/where record attached to every W&B run."""

from __future__ import annotations

import getpass
import os
import shlex
import socket
import subprocess
import sys
from dataclasses import asdict, dataclass
from datetime import UTC, datetime


@dataclass
class RunRecord:
    user: str
    git_author: str
    git_commit: str
    git_dirty: bool
    slurm_job_id: str | None
    slurm_node: str | None
    hostname: str
    image_sha: str
    command: str
    timestamp_utc: str

    def to_dict(self) -> dict:
        return asdict(self)


def _git(*args: str) -> str | None:
    try:
        out = subprocess.run(["git", *args], capture_output=True, text=True, timeout=10, check=True)
        return out.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


def collect_run_record() -> RunRecord:
    """Never raises: missing git/SLURM information is recorded as unknown/None."""
    try:
        user = getpass.getuser()
    except Exception:  # noqa: BLE001 - getuser can fail in containers
        user = os.environ.get("USER", "unknown")
    # Inside the container there is no .git: the build bakes the commit into the environment.
    commit = os.environ.get("NERPROJ_GIT_COMMIT") or _git("rev-parse", "HEAD")
    if os.environ.get("NERPROJ_GIT_DIRTY"):
        status = os.environ["NERPROJ_GIT_DIRTY"] not in ("", "0", "false")
    else:
        status = _git("status", "--porcelain", "--untracked-files=no") if commit else None
    return RunRecord(
        user=user,
        git_author=_git("config", "user.name") or "unknown",
        git_commit=commit or "unknown",
        git_dirty=bool(status),
        slurm_job_id=os.environ.get("SLURM_JOB_ID"),
        slurm_node=os.environ.get("SLURMD_NODENAME"),
        hostname=socket.gethostname(),
        image_sha=os.environ.get("NERPROJ_IMAGE_SHA", ""),
        command=shlex.join(sys.argv),
        timestamp_utc=datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
    )
