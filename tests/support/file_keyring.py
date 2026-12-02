import json
import os
from pathlib import Path
import keyring.backend


class FileKeyringBackend(keyring.backend.KeyringBackend):

    priority = 10

    def _file_path(self) -> Path:
        custom = os.environ.get("TEST_KEYRING_FILE", "").strip()
        if custom:
            return Path(custom)
        home = os.environ.get("AGENT_RUNTIME_HOME", "").strip()
        if home:
            return Path(home) / "test_keyring_store.json"
        return Path("test_keyring_store.json").resolve()

    def _load(self) -> dict[str, dict[str, str]]:
        p = self._file_path()
        if not p.exists():
            return {}
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else {}
        except Exception:
            return {}

    def _save(self, data: dict[str, dict[str, str]]) -> None:
        p = self._file_path()
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(data, indent=2, sort_keys=True), encoding="utf-8")

    def get_password(self, service: str, username: str) -> str | None:
        data = self._load()
        return data.get(service, {}).get(username)

    def set_password(self, service: str, username: str, password: str) -> None:
        data = self._load()
        data.setdefault(service, {})[username] = password
        self._save(data)

    def delete_password(self, service: str, username: str) -> None:
        data = self._load()
        if service in data and username in data[service]:
            del data[service][username]
            self._save(data)