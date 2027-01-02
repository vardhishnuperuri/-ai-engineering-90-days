"""Keep legacy bare imports isolated while root pytest runs all day suites."""

from pathlib import Path

import pytest

from repo_test_support import activate_day_imports, capture_active_day


@pytest.hookimpl(trylast=True)
def pytest_collection_finish(session: pytest.Session) -> None:
    capture_active_day()


@pytest.fixture(autouse=True)
def _activate_test_day(request: pytest.FixtureRequest):
    test_path = Path(str(request.node.path)).resolve()
    if test_path.parent.name.startswith("day-"):
        activate_day_imports(test_path.parent)
