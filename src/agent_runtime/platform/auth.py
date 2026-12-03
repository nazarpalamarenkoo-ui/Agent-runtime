import base64
from datetime import UTC, datetime, timedelta
from enum import StrEnum
import json
from pathlib import Path
from typing import Any, Final

import httpx
from pydantic import Field

from agent_runtime.common.clock import Clock, SystemClock
from agent_runtime.common.secrets import KeyringSecretStore, Secret, SecretEntry, SecretStore
from agent_runtime.contracts.base import StrictInt, StrictModel, UtcDatetime

DEVICE_TOKEN_CREDENTIAL_REF: Final[str] = "platform_device_access_token"
DEFAULT_CACHE_TTL_SECONDS: Final[int] = 24 * 3600  # 24 hours


class RuntimeAuthState(StrEnum):
    UNAUTHENTICATED = "UNAUTHENTICATED"
    AUTHENTICATED = "AUTHENTICATED"
    REAUTH_REQUIRED = "REAUTH_REQUIRED"


class DeviceAuthError(Exception):
    """Raised when device_access_token is missing, expired, or revoked."""

    def __init__(self, state: RuntimeAuthState, message: str) -> None:
        super().__init__(message)
        self.state = state
        self.message = message


class DeviceTokenClaims(StrictModel):
    sub: str
    typ: str
    scope: str = "runtime"
    jti: str = ""
    exp: UtcDatetime


class DeviceAuthStatus(StrictModel):
    state: RuntimeAuthState
    user_id: str | None = None
    username: str | None = None
    email: str | None = None
    scope: str | None = None
    jti: str | None = None
    expires_at: UtcDatetime | None = None
    backend_url: str | None = None
    config_bundle_id: StrictInt | None = None
    cache_stale: bool = False
    message: str = ""


def parse_device_jwt_claims(raw_token: str) -> DeviceTokenClaims:
    """Decodes and validates device JWT claims (sub, typ='device', exp)."""
    clean = raw_token.strip()
    parts = clean.split(".")
    if len(parts) != 3:
        raise ValueError("Invalid JWT format: expected 3 dot-separated segments (header.payload.signature)")

    payload_b64 = parts[1]
    padding = "=" * (-len(payload_b64) % 4)
    try:
        raw_json = base64.urlsafe_b64decode(payload_b64 + padding).decode("utf-8")
        data = json.loads(raw_json)
    except Exception as exc:
        raise ValueError(f"Failed decoding JWT payload: {exc}") from exc

    if not isinstance(data, dict):
        raise ValueError("JWT payload must be a JSON object")

    typ = data.get("typ")
    if typ != "device":
        raise ValueError(
            f"Invalid token type '{typ}': expected 'device' token issued via POST /device/tokens"
        )

    sub = str(data.get("sub", "")).strip()
    if not sub:
        raise ValueError("Device JWT is missing 'sub' (user_id) claim")

    exp_raw = data.get("exp")
    if not isinstance(exp_raw, int | float):
        raise ValueError("Device JWT is missing numeric 'exp' timestamp")

    exp_dt = datetime.fromtimestamp(float(exp_raw), tz=UTC)
    return DeviceTokenClaims(
        sub=sub,
        typ="device",
        scope=str(data.get("scope", "runtime")),
        jti=str(data.get("jti", "")),
        exp=exp_dt,
    )


class CredentialProvider:
    """Stores and retrieves device_access_token via the OS keyring."""

    def __init__(self, secret_store: SecretStore | None = None) -> None:
        self.secret_store = secret_store or KeyringSecretStore()

    def get_device_token(self) -> Secret | None:
        entry = self.secret_store.get_secret(DEVICE_TOKEN_CREDENTIAL_REF)
        return entry.secret if entry is not None else None

    def save_device_token(self, raw_token: str, backend_host: str = "localhost") -> None:
        clean = raw_token.strip()
        set_fn = getattr(self.secret_store, "set_secret", None)
        if callable(set_fn):
            set_fn(DEVICE_TOKEN_CREDENTIAL_REF, clean, [backend_host, "localhost", "127.0.0.1"])
            return

        import keyring
        payload = json.dumps(
            {"secret": clean, "allowed_hosts": [backend_host.lower(), "localhost", "127.0.0.1"]},
            ensure_ascii=False,
        )
        keyring.set_password(KeyringSecretStore.SERVICE_NAME, DEVICE_TOKEN_CREDENTIAL_REF, payload)

    def clear_device_token(self) -> None:
        if hasattr(self.secret_store, "_store"):
            self.secret_store._store.pop(DEVICE_TOKEN_CREDENTIAL_REF, None)  # type: ignore[attr-defined]
            return
        try:
            import keyring
            keyring.delete_password(KeyringSecretStore.SERVICE_NAME, DEVICE_TOKEN_CREDENTIAL_REF)
        except Exception:
            pass


class PlatformAuthManager:
    """Manages device authentication state and TTL-cached platform metadata."""

    def __init__(
        self,
        runtime_home: Path,
        credential_provider: CredentialProvider | None = None,
        clock: Clock | None = None,
        cache_ttl_seconds: int = DEFAULT_CACHE_TTL_SECONDS,
    ) -> None:
        self.runtime_home = runtime_home.resolve()
        self.credential_provider = credential_provider or CredentialProvider()
        self.clock = clock or SystemClock()
        self.cache_ttl_seconds = cache_ttl_seconds
        self.meta_path = self.runtime_home / "platform_auth.json"
        self.bundle_cache_path = self.runtime_home / "platform_bundle_cache.json"

    def _read_meta(self) -> dict[str, Any]:
        if not self.meta_path.is_file():
            return {}
        try:
            data = json.loads(self.meta_path.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else {}
        except Exception:
            return {}

    def _write_meta(self, data: dict[str, Any]) -> None:
        self.runtime_home.mkdir(parents=True, exist_ok=True)
        self.meta_path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    def get_status(self) -> DeviceAuthStatus:
        meta = self._read_meta()
        secret = self.credential_provider.get_device_token()

        if secret is None:
            if meta.get("state") == RuntimeAuthState.REAUTH_REQUIRED.value:
                return DeviceAuthStatus(
                    state=RuntimeAuthState.REAUTH_REQUIRED,
                    backend_url=meta.get("backend_url"),
                    message=meta.get("message", "Device token was revoked or expired. Please re-authenticate."),
                )
            return DeviceAuthStatus(
                state=RuntimeAuthState.UNAUTHENTICATED,
                message="Device is not authenticated. Run 'agentctl auth login --token <device_token>'.",
            )

        try:
            claims = parse_device_jwt_claims(secret.get_secret_value())
        except ValueError as exc:
            return DeviceAuthStatus(
                state=RuntimeAuthState.REAUTH_REQUIRED,
                message=f"Stored device token is malformed: {exc}",
            )

        now = self.clock.now()
        if claims.exp <= now:
            return DeviceAuthStatus(
                state=RuntimeAuthState.REAUTH_REQUIRED,
                user_id=claims.sub,
                scope=claims.scope,
                jti=claims.jti,
                expires_at=claims.exp,
                backend_url=meta.get("backend_url"),
                config_bundle_id=meta.get("config_bundle_id"),
                message=f"Device token expired at {claims.exp.isoformat()}. Generate a new token on the platform.",
            )

        if meta.get("state") == RuntimeAuthState.REAUTH_REQUIRED.value:
            return DeviceAuthStatus(
                state=RuntimeAuthState.REAUTH_REQUIRED,
                user_id=claims.sub,
                scope=claims.scope,
                jti=claims.jti,
                expires_at=claims.exp,
                backend_url=meta.get("backend_url"),
                config_bundle_id=meta.get("config_bundle_id"),
                message=meta.get("message", "Backend rejected device token (revoked). Please login again."),
            )

        cache_stale = self.is_bundle_cache_stale()
        return DeviceAuthStatus(
            state=RuntimeAuthState.AUTHENTICATED,
            user_id=claims.sub,
            username=meta.get("username"),
            email=meta.get("email"),
            scope=claims.scope,
            jti=claims.jti,
            expires_at=claims.exp,
            backend_url=meta.get("backend_url"),
            config_bundle_id=meta.get("config_bundle_id"),
            cache_stale=cache_stale,
            message="Device is authenticated.",
        )

    def require_authenticated(self) -> DeviceAuthStatus:
        """Raises DeviceAuthError if the device is not authenticated."""
        st = self.get_status()
        if st.state != RuntimeAuthState.AUTHENTICATED:
            raise DeviceAuthError(st.state, st.message)
        return st

    def login_with_token(
        self,
        raw_token: str,
        *,
        backend_url: str | None = None,
        config_bundle_id: int | None = None,
        username: str | None = None,
        email: str | None = None,
    ) -> DeviceAuthStatus:
        claims = parse_device_jwt_claims(raw_token)
        now = self.clock.now()
        if claims.exp <= now:
            raise ValueError(f"Cannot login with an already expired device token (exp={claims.exp.isoformat()})")

        from urllib.parse import urlparse
        host = (urlparse(backend_url).hostname or "localhost") if backend_url else "localhost"
        self.credential_provider.save_device_token(raw_token, backend_host=host)

        meta = {
            "state": RuntimeAuthState.AUTHENTICATED.value,
            "user_id": claims.sub,
            "username": username,
            "email": email,
            "scope": claims.scope,
            "jti": claims.jti,
            "expires_at": claims.exp.isoformat(),
            "backend_url": backend_url.rstrip("/") if backend_url else None,
            "config_bundle_id": config_bundle_id,
            "updated_at": now.isoformat(),
            "message": "Device authenticated.",
        }
        self._write_meta(meta)
        return self.get_status()

    def mark_reauth_required(self, reason: str) -> DeviceAuthStatus:
        meta = self._read_meta()
        meta["state"] = RuntimeAuthState.REAUTH_REQUIRED.value
        meta["message"] = reason
        meta["updated_at"] = self.clock.now().isoformat()
        self._write_meta(meta)
        return self.get_status()

    def logout(self) -> DeviceAuthStatus:
        self.credential_provider.clear_device_token()
        if self.meta_path.exists():
            try:
                self.meta_path.unlink()
            except OSError:
                pass
        return self.get_status()

    def save_bundle_cache(self, bundle_data: dict[str, Any]) -> None:
        payload = {
            "cached_at": self.clock.now().isoformat(),
            "ttl_seconds": self.cache_ttl_seconds,
            "bundle": bundle_data,
        }
        self.bundle_cache_path.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

    def load_bundle_cache(self) -> tuple[dict[str, Any] | None, bool]:
        """Returns (bundle_dict, is_stale)."""
        if not self.bundle_cache_path.is_file():
            return None, False
        try:
            data = json.loads(self.bundle_cache_path.read_text(encoding="utf-8"))
            cached_at = datetime.fromisoformat(data["cached_at"])
            ttl = int(data.get("ttl_seconds", self.cache_ttl_seconds))
            is_stale = (self.clock.now() - cached_at) > timedelta(seconds=ttl)
            return data.get("bundle"), is_stale
        except Exception:
            return None, True

    def is_bundle_cache_stale(self) -> bool:
        _, stale = self.load_bundle_cache()
        return stale


class AuthenticatedTransport:
    """Attaches Authorization: Bearer <device_access_token> and handles 401 reauth."""

    def __init__(
        self,
        auth_manager: PlatformAuthManager,
        base_url: str | None = None,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self.auth_manager = auth_manager
        self.base_url = (base_url or auth_manager.get_status().backend_url or "").rstrip("/")
        self._client = client

    async def request(
        self,
        method: str,
        path: str,
        *,
        json_body: dict[str, Any] | None = None,
        params: dict[str, Any] | None = None,
    ) -> httpx.Response:
        status = self.auth_manager.require_authenticated()
        secret = self.auth_manager.credential_provider.get_device_token()
        if secret is None:
            raise DeviceAuthError(RuntimeAuthState.UNAUTHENTICATED, "Missing device token")

        target_base = self.base_url or (status.backend_url or "")
        if not target_base:
            raise ValueError("Platform backend_url is not configured")

        headers = {
            "Authorization": f"Bearer {secret.get_secret_value()}",
            "Accept": "application/json",
        }

        owns_client = self._client is None
        client = self._client or httpx.AsyncClient(base_url=target_base, timeout=20.0, follow_redirects=False)
        try:
            resp = await client.request(method, path, json=json_body, params=params, headers=headers)
        finally:
            if owns_client:
                await client.aclose()

        if resp.status_code == 401:
            self.auth_manager.mark_reauth_required(
                "Platform backend returned 401 Unauthorized (device token expired or revoked)."
            )
            raise DeviceAuthError(
                RuntimeAuthState.REAUTH_REQUIRED,
                "Device token was rejected by platform backend (401 Unauthorized). Re-authentication required.",
            )

        return resp