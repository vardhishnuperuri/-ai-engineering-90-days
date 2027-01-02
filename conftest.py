"""Keep legacy bare imports isolated while root pytest runs all day suites."""

from pathlib import Path

import pytest

from repo_test_support import activate_day_imports, capture_active_day


def _owning_day(path: Path) -> Path | None:
    for directory in path.parents:
        if directory.name.startswith("day-"):
            return directory
    return None


def pytest_collect_file(file_path: Path, parent):
    """Activate the owning project before pytest imports a nested test module."""
    day_directory = _owning_day(file_path)
    if day_directory is not None:
        activate_day_imports(day_directory)


@pytest.hookimpl(trylast=True)
def pytest_collection_finish(session: pytest.Session) -> None:
    capture_active_day()


@pytest.fixture(autouse=True)
def _activate_test_day(request: pytest.FixtureRequest):
    test_path = Path(str(request.node.path)).resolve()
    day_directory = _owning_day(test_path)
    if day_directory is not None:
        activate_day_imports(day_directory)
