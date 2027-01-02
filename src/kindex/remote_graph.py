"""Remote graph selection and credential lookup."""

from __future__ import annotations

import os
from pathlib import Path

from . import notify
from .config import Config, RemoteGraphConfig


def remote_for(config: Config, project_root: Path) -> RemoteGraphConfig | None:
    """Use the user's remote only when the session has no local selection.

    A profile rooted at a broad folder such as home keeps everything below
    that folder local.
    """
    if config.remote is None or config._local_graph_chosen:
        return None
    if os.environ.get("KIN_REMOTE", "").strip().lower() in {"off", "0", "false"}:
        return None
    try:
        os.lstat(project_root / ".kin")
    except FileNotFoundError:
        return config.remote
    except (OSError, ValueError):
        return None
    return None


def _credential(env: str, keychain: str) -> str:
    value = os.environ.get(env, "").strip() if env else ""
    if not value and keychain:
        value = notify._keychain_get(keychain).strip()
    return value


def credentials(remote: RemoteGraphConfig) -> tuple[str, str] | None:
    """Resolve each credential independently, preferring its environment variable."""
    client_id = _credential(remote.client_id_env, remote.client_id_keychain)
    secret = _credential(remote.client_secret_env, remote.client_secret_keychain)
    return (client_id, secret) if client_id and secret else None
