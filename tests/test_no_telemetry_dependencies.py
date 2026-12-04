import importlib.util
import pytest

FORBIDDEN_PACKAGES = ("langsmith", "langchain", "langgraph")

@pytest.mark.parametrize("pkg_name", FORBIDDEN_PACKAGES)
def test_telemetry_and_langchain_packages_not_installed(pkg_name: str):
    spec = importlib.util.find_spec(pkg_name)
    assert spec is None, (
        f"Security violation: package '{pkg_name}' is installed in environment! "
        "Uninstall it immediately to preserve local-first zero-telemetry invariant."
    )