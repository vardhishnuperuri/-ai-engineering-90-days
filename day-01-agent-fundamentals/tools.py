"""Simple tools for a beginner-friendly AI research agent.

Functions in this module:
- ``calculate`` safely works out basic arithmetic without running Python code.
- ``search_wikipedia`` finds a short introduction to a topic on Wikipedia.
- ``get_current_date`` returns today's date using the computer's local timezone.
"""

import ast
import json
import math
import operator
from datetime import datetime
from typing import Union
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

Number = Union[int, float]
_MAX_EXPRESSION_LENGTH = 256
_MAX_INTEGER_BITS = 4096
_MAX_POWER_EXPONENT = 100


def _check_number(value: Number) -> Number:
    """Reject non-finite or excessively large numbers produced by a calculation."""
    if type(value) not in (int, float):
        raise ValueError("Only real-number results are supported.")
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError("The calculation produced a non-finite number.")
    if isinstance(value, int) and value.bit_length() > _MAX_INTEGER_BITS:
        raise ValueError("The calculation produced an integer that is too large.")
    return value


def _evaluate_expression(node: ast.AST) -> Number:
    """Evaluate one allowed piece of a calculator expression."""
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        return _check_number(node.value)

    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        value = _evaluate_expression(node.operand)
        if isinstance(node.op, ast.UAdd):
            return _check_number(+value)
        return _check_number(-value)

    if isinstance(node, ast.BinOp):
        left = _evaluate_expression(node.left)
        right = _evaluate_expression(node.right)
        operations = {
            ast.Add: operator.add,
            ast.Sub: operator.sub,
            ast.Mult: operator.mul,
            ast.Div: operator.truediv,
            ast.FloorDiv: operator.floordiv,
            ast.Mod: operator.mod,
            ast.Pow: operator.pow,
        }
        operation = operations.get(type(node.op))
        if operation is None:
            raise ValueError("That math operator is not supported.")
        if isinstance(node.op, ast.Pow) and abs(right) > _MAX_POWER_EXPONENT:
            raise ValueError(
                "For safety, exponents must be between -100 and 100."
            )
        try:
            return _check_number(operation(left, right))
        except ZeroDivisionError as error:
            raise ZeroDivisionError("Cannot divide by zero.") from error
        except OverflowError as error:
            raise ValueError("The calculation is too large.") from error

    raise ValueError("Use only numbers and basic arithmetic operators.")


def calculate(expression: str) -> Number:
    """Safely calculate basic arithmetic such as ``"(2 + 3) * 4"``.

    This function parses the text as a math expression and only permits numbers,
    parentheses, plus, minus, multiplication, division, modulo, and powers. It
    never runs the expression as Python code.
    """
    if not isinstance(expression, str):
        raise ValueError("The expression must be text.")
    if len(expression) > _MAX_EXPRESSION_LENGTH:
        raise ValueError("The expression is too long.")

    try:
        parsed = ast.parse(expression, mode="eval")
    except SyntaxError as error:
        raise ValueError("Enter a valid arithmetic expression.") from error

    return _evaluate_expression(parsed.body)


def search_wikipedia(query: str) -> str:
    """Search Wikipedia and return the first result's short introductory text.

    The search uses Wikipedia's public API, so an internet connection is
    required. Network or response errors are reported as ``RuntimeError``.
    """
    if not isinstance(query, str) or not query.strip():
        raise ValueError("Enter a topic to search for.")

    parameters = urlencode(
        {
            "action": "query",
            "generator": "search",
            "gsrsearch": query.strip(),
            "gsrlimit": 1,
            "prop": "extracts",
            "exintro": 1,
            "explaintext": 1,
            "format": "json",
            "utf8": 1,
        }
    )
    request = Request(
        "https://en.wikipedia.org/w/api.php?" + parameters,
        headers={"User-Agent": "MiniAIResearchAgent/1.0 (beginner learning project)"},
    )

    try:
        with urlopen(request, timeout=10) as response:
            response_body = response.read(1_000_001)
    except HTTPError as error:
        raise RuntimeError(
            "Wikipedia returned an HTTP error: {0}.".format(error.code)
        ) from error
    except (URLError, TimeoutError) as error:
        raise RuntimeError("Could not reach Wikipedia: {0}.".format(error)) from error

    if len(response_body) > 1_000_000:
        raise RuntimeError("Wikipedia's response was larger than expected.")

    try:
        data = json.loads(response_body.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise RuntimeError("Wikipedia returned unreadable data.") from error

    if not isinstance(data, dict):
        raise RuntimeError("Wikipedia returned an unexpected response.")
    query_data = data.get("query")
    pages = query_data.get("pages") if isinstance(query_data, dict) else None
    if not isinstance(pages, dict) or not pages:
        return "No Wikipedia results found for: {0}".format(query.strip())

    page = next(iter(pages.values()))
    if not isinstance(page, dict):
        raise RuntimeError("Wikipedia returned an unexpected search result.")
    title = page.get("title")
    extract = page.get("extract")
    if not isinstance(title, str) or not isinstance(extract, str):
        raise RuntimeError("Wikipedia's search result was missing its title or summary.")

    return "{0}\n{1}".format(title, extract or "No introductory summary is available.")


def get_current_date() -> str:
    """Return today's date in local time as ``YYYY-MM-DD``.

    This is useful when an agent needs to understand what "today" means on the
    computer running it.
    """
    return datetime.now().astimezone().date().isoformat()
