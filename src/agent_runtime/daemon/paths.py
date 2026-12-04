import os
from pathlib import Path
from typing import Final

import platformdirs

ENV_RUNTIME_HOME: Final[str] = "AGENT_RUNTIME_HOME"
APP_NAME: Final[str] = "agent-runtime"


def resolve_runtime_home(override: Path | str | None = None) -> Path:
    if override is not None:
        home = Path(override).resolve()
    else:
        env_val = os.environ.get(ENV_RUNTIME_HOME, "").strip()
        if env_val:
            home = Path(env_val).resolve()
        else:
            home = Path(platformdirs.user_data_dir(APP_NAME, appauthor=False)).resolve()

    home.mkdir(parents=True, exist_ok=True)
    return home


def daemon_lock_path(runtime_home: Path) -> Path:
    return runtime_home / "daemon.lock"


def control_json_path(runtime_home: Path) -> Path:
    return runtime_home / "control.json"


def logs_dir_path(runtime_home: Path) -> Path:
    d = runtime_home / "logs"
    d.mkdir(parents=True, exist_ok=True)
    return d


def tokens_dir_path(runtime_home: Path) -> Path:
    d = runtime_home / "tokens"
    d.mkdir(parents=True, exist_ok=True)
    return d


def mcp_recipes_path(runtime_home: Path) -> Path:
    return runtime_home / "mcp_servers.json"