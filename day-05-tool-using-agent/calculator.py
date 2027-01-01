"""A small calculator with strict, explicit operation and argument checks."""

import math
from numbers import Real
from typing import Any


def calculate(operation: str, a: Real, b: Real) -> int | float:
    """Run one supported arithmetic operation; never evaluate code strings."""
    if operation not in {"add", "subtract", "multiply", "divide"}:
        raise ValueError("Unsupported calculator operation.")
    if type(a) not in (int, float) or type(b) not in (int, float):
        raise ValueError("Calculator arguments must be numbers.")
    if any(isinstance(value, float) and not math.isfinite(value) for value in (a, b)):
        raise ValueError("Calculator arguments must be finite numbers.")
    if operation == "divide" and b == 0:
        raise ValueError("Cannot divide by zero.")
    result = {
        "add": lambda: a + b,
        "subtract": lambda: a - b,
        "multiply": lambda: a * b,
        "divide": lambda: a / b,
    }[operation]()
    if isinstance(result, float) and not math.isfinite(result):
        raise ValueError("Calculation result is outside the supported range.")
    return result


def dispatch_tool(name: Any, arguments: Any) -> dict[str, Any]:
    """Validate a model tool request and return a JSON-compatible result."""
    if name != "calculate":
        raise ValueError("Unknown tool requested.")
    if not isinstance(arguments, dict) or set(arguments) != {"operation", "a", "b"}:
        raise ValueError("Calculator requires operation, a, and b only.")
    return {"result": calculate(arguments["operation"], arguments["a"], arguments["b"])}
