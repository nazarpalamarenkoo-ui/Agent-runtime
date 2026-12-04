import asyncio
import importlib
import sys


def test_python_version_is_311() -> None:
    assert sys.version_info[:2] == (3, 11)


def test_package_is_importable_from_installed_src_layout() -> None:
    module = importlib.import_module("agent_runtime")
    assert module.__file__ is not None
    assert "src" in module.__file__.replace("\\", "/")


async def test_async_tests_run_in_auto_mode() -> None:
    await asyncio.sleep(0)