"""Isolate legacy bare-module imports during pytest and unittest discovery."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from typing import Iterable

_ROOT = Path(__file__).resolve().parent
_ACTIVE_DAY: Path | None = None
_DAY_MODULES: dict[Path, dict[str, object]] = {}


def _day_from_file(file_name: str | Path | None) -> Path | None:
    if not file_name:
        return None
    try:
        relative = Path(file_name).resolve().relative_to(_ROOT)
    except (OSError, ValueError):
        return None
    if relative.parts and relative.parts[0].startswith("day-"):
        return _ROOT / relative.parts[0]
    return None


def capture_active_day() -> None:
    """Keep references to the current day's modules for isolated test calls."""
    if _ACTIVE_DAY is None:
        return
    _DAY_MODULES[_ACTIVE_DAY] = {
        name: module
        for name, module in sys.modules.items()
        if "." not in name and _day_from_file(getattr(module, "__file__", None)) == _ACTIVE_DAY
    }


def activate_day_imports(day_directory: str | Path) -> None:
    """Select one day's bare imports and make future root packages importable."""
    global _ACTIVE_DAY
    day_path = Path(day_directory).resolve()
    if day_path.is_file():
        day_path = day_path.parent
    if _ACTIVE_DAY == day_path:
        _prioritize_paths(day_path)
        return

    capture_active_day()
    for name, module in list(sys.modules.items()):
        module_file = getattr(module, "__file__", None)
        if (
            "." not in name
            and module_file
            and Path(module_file).name != "__init__.py"
            and _day_from_file(module_file) is not None
        ):
            del sys.modules[name]
    _ACTIVE_DAY = day_path
    _prioritize_paths(day_path)
    sys.modules.update(_DAY_MODULES.get(day_path, {}))


def _prioritize_paths(day_path: Path) -> None:
    for path in (str(_ROOT), str(day_path)):
        if path in sys.path:
            sys.path.remove(path)
    sys.path[:0] = [str(day_path), str(_ROOT)]


class _DaySuite(unittest.TestSuite):
    """Switch the legacy import context before running one day's test suite."""

    def __init__(self, tests: Iterable[unittest.TestCase], day_path: Path):
        super().__init__(tests)
        self.day_path = day_path

    def run(self, result: unittest.TestResult, debug: bool = False) -> unittest.TestResult:
        activate_day_imports(self.day_path)
        return super().run(result, debug)


def isolate_unittest_suite(tests: unittest.TestSuite, day_directory: str | Path) -> unittest.TestSuite:
    """Snapshot imports after unittest loads a day's tests, then wrap its suite."""
    day_path = Path(day_directory).resolve()
    capture_active_day()
    return _DaySuite(tests, day_path)


def discover_day_tests(loader: unittest.TestLoader, day_file: str | Path, pattern: str | None) -> unittest.TestSuite:
    """Discover test files within one day package as standalone modules."""
    day_path = Path(day_file).resolve().parent
    day_loader = unittest.TestLoader()
    day_loader.testMethodPrefix = loader.testMethodPrefix
    day_loader.sortTestMethodsUsing = loader.sortTestMethodsUsing
    day_loader.testNamePatterns = loader.testNamePatterns
    tests = day_loader.discover(
        start_dir=str(day_path),
        pattern=pattern or "test*.py",
        top_level_dir=str(day_path),
    )
    return isolate_unittest_suite(tests, day_path)
