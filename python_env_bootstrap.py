#!/usr/bin/env python3

from __future__ import annotations

import os
from pathlib import Path
import pwd
import sys


def user_site_for(username: str, *, local_dir: str = ".local") -> Path | None:
    try:
        home = Path(pwd.getpwnam(username).pw_dir)
    except KeyError:
        return None
    version = f"python{sys.version_info.major}.{sys.version_info.minor}"
    return home / local_dir / "lib" / version / "site-packages"


def append_user_site(candidates: list[Path], username: str | None) -> None:
    if not username:
        return
    for local_dir in (".local", ".local.bak"):
        path = user_site_for(username, local_dir=local_dir)
        if path is not None and path not in candidates:
            candidates.append(path)


def candidate_user_sites() -> list[Path]:
    candidates: list[Path] = []
    append_user_site(candidates, os.getenv("USER"))
    append_user_site(candidates, os.getenv("LOGNAME"))
    append_user_site(candidates, os.getenv("SUDO_USER"))
    return candidates


def bootstrap_user_site() -> list[str]:
    added = []
    for path in candidate_user_sites():
        if path.exists() and str(path) not in sys.path:
            sys.path.append(str(path))
            added.append(str(path))
    return added


def build_pythonpath_with_user_site(base_env: dict[str, str] | None = None) -> dict[str, str]:
    env = dict(os.environ if base_env is None else base_env)
    existing = [item for item in env.get("PYTHONPATH", "").split(":") if item]
    for path in candidate_user_sites():
        text = str(path)
        if path.exists() and text not in existing:
            existing.append(text)
    if existing:
        env["PYTHONPATH"] = ":".join(existing)
    return env
