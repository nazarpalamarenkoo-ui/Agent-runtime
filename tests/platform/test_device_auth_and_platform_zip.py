import base64
from datetime import UTC, datetime, timedelta
import io
import json
from pathlib import Path
import zipfile
import httpx
import pytest

from agent_runtime.common.secrets import DictSecretStore
from agent_runtime.packaging.bundle import import_pipeline_bundle
from agent_runtime.platform.auth import (
    AuthenticatedTransport,
    CredentialProvider,
    DeviceAuthError,
    PlatformAuthManager,
    RuntimeAuthState,
)


def _make_fake_device_jwt(
    user_id: int = 42,
    typ: str = "device",
    scope: str = "runtime:full",
    ttl_seconds: int = 30 * 86400,
) -> str:
    header = base64.urlsafe_b64encode(b'{"alg":"HS256","typ":"JWT"}').decode().rstrip("=")
    exp = int((datetime.now(UTC) + timedelta(seconds=ttl_seconds)).timestamp())
    payload_dict = {
        "sub": str(user_id),
        "typ": typ,
        "scope": scope,
        "jti": "test_jti_123",
        "exp": exp,
    }
    payload = base64.urlsafe_b64encode(json.dumps(payload_dict).encode()).decode().rstrip("=")
    sig = base64.urlsafe_b64encode(b"fakesig").decode().rstrip("=")
    return f"{header}.{payload}.{sig}"


@pytest.mark.asyncio
async def test_device_auth_lifecycle_and_401_reauth_transition(tmp_path: Path):
    rt_home = tmp_path / "rt_home"
    store = DictSecretStore({})
    cred_provider = CredentialProvider(store)
    auth_mgr = PlatformAuthManager(rt_home, credential_provider=cred_provider)

    # 1. Initially UNAUTHENTICATED
    st0 = auth_mgr.get_status()
    assert st0.state == RuntimeAuthState.UNAUTHENTICATED

    # 2. Web token with typ='access' rejected (typ='device' required)
    web_jwt = _make_fake_device_jwt(typ="access")
    with pytest.raises(ValueError, match="expected 'device'"):
        auth_mgr.login_with_token(web_jwt)

    # 3. Successful login with 30-day device_access_token
    dev_jwt = _make_fake_device_jwt(user_id=7, typ="device", scope="bundle:read")
    st1 = auth_mgr.login_with_token(
        dev_jwt,
        backend_url="https://api.platform.local",
        config_bundle_id=15,
    )
    assert st1.state == RuntimeAuthState.AUTHENTICATED
    assert st1.user_id == "7"
    assert st1.config_bundle_id == 15

    # 4. Backend 401 (device revoked) -> automatic transition to REAUTH_REQUIRED
    def _mock_handler(request: httpx.Request) -> httpx.Response:
        assert request.headers["Authorization"] == f"Bearer {dev_jwt}"
        return httpx.Response(401, json={"detail": "Invalid or expired device token"})

    mock_client = httpx.AsyncClient(
        base_url="https://api.platform.local",
        transport=httpx.MockTransport(_mock_handler),
    )
    transport = AuthenticatedTransport(auth_mgr, client=mock_client)
    try:
        with pytest.raises(DeviceAuthError) as exc_info:
            await transport.request("GET", "/config-bundles/15/effective")
        assert exc_info.value.state == RuntimeAuthState.REAUTH_REQUIRED
        assert auth_mgr.get_status().state == RuntimeAuthState.REAUTH_REQUIRED
    finally:
        await mock_client.aclose()


def test_import_platform_website_config_bundle_zip(tmp_path: Path):
    website_zip = tmp_path / "website_bundle.zip"
    skill_md = "---\nname: Clean FastAPI\ndescription: FastAPI rules\n---\n\nAlways use Depends and Pydantic v2.\n"

    agent_json = {
        "schema_version": 1,
        "bundle": {"id": 5, "name": "FastAPI Backend Bundle", "description": "From platform"},
        "agent_profile": {"id": 2, "name": "backend-developer"},
        "skills": [
            {
                "id": 11,
                "dir": "clean-fastapi",
                "path": "skills/clean-fastapi/SKILL.md",
                "content_hash": "abc",
                "archived": False,
            }
        ],
        "tools": [],
        "knowledge_packs": [],
        "version_hash": "0" * 64,
    }

    with zipfile.ZipFile(website_zip, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("agent.json", json.dumps(agent_json, indent=2))
        zf.writestr("skills/clean-fastapi/SKILL.md", skill_md)

    rt_home = tmp_path / "rt_home"
    target_dir = tmp_path / "imported_bundle"

    spec, manifest, pipe_path = import_pipeline_bundle(
        website_zip,
        target_dir,
        runtime_home=rt_home,
    )

    assert spec.pipeline.id == "fastapi_backend_bundle"
    assert spec.agents[0].profile == "backend-developer"
    assert spec.agents[0].skills == ("clean-fastapi",)
    assert pipe_path.is_file()
    assert (rt_home / "skills" / "clean-fastapi" / "SKILL.md").is_file()