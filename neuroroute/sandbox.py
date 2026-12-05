"""Arithmetic and calendar tools.

The only executed language is a whitelist of arithmetic AST nodes.
Names, calls, attributes, and strings are rejected. Dates go through
``datetime.date``, not through ``eval``.
"""

from __future__ import annotations

import ast
import re
from datetime import date, timedelta

_MONTHS = {
    "january": 1, "february": 2, "march": 3, "april": 4, "may": 5, "june": 6,
    "july": 7, "august": 8, "september": 9, "october": 10, "november": 11, "december": 12,
    "jan": 1, "feb": 2, "mar": 3, "apr": 4, "jun": 6, "jul": 7, "aug": 8,
    "sep": 9, "sept": 9, "oct": 10, "nov": 11, "dec": 12,
}


def _fold(node: ast.AST) -> float:
    if isinstance(node, ast.Constant):
        return float(node.value)
    if isinstance(node, ast.UnaryOp):
        inner = _fold(node.operand)
        return inner if isinstance(node.op, ast.UAdd) else -inner
    if isinstance(node, ast.BinOp):
        left = _fold(node.left)
        right = _fold(node.right)
        if isinstance(node.op, ast.Add):
            return left + right
        if isinstance(node.op, ast.Sub):
            return left - right
        if isinstance(node.op, ast.Mult):
            return left * right
        if isinstance(node.op, ast.Div):
            return left / right
        if isinstance(node.op, ast.FloorDiv):
            return float(left // right)
        if isinstance(node.op, ast.Mod):
            return float(left % right)
        if isinstance(node.op, ast.Pow):
            if abs(right) > 12:
                raise OverflowError
            return float(left ** right)
    raise ValueError("unsupported")


def _safe_node(node: ast.AST) -> bool:
    if isinstance(node, ast.Expression):
        return _safe_node(node.body)
    if isinstance(node, ast.Constant):
        return isinstance(node.value, (int, float)) and not isinstance(node.value, bool)
    if isinstance(node, ast.UnaryOp):
        return isinstance(node.op, (ast.UAdd, ast.USub)) and _safe_node(node.operand)
    if isinstance(node, ast.BinOp):
        return isinstance(
            node.op, (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.FloorDiv, ast.Mod, ast.Pow)
        ) and _safe_node(node.left) and _safe_node(node.right)
    return False


def safe_calc(expr: str) -> float | None:
    """Evaluate a pure arithmetic expression. Anything else returns None."""
    if not expr or len(expr) > 200:
        return None
    if re.search(r"[A-Za-z_]", expr):
        return None
    try:
        tree = ast.parse(expr, mode="eval")
    except SyntaxError:
        return None
    if not _safe_node(tree):
        return None
    try:
        value = _fold(tree.body)
    except (ZeroDivisionError, OverflowError, ValueError, TypeError, ArithmeticError):
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    if value != value or abs(value) > 1e12:  # NaN or absurd
        return None
    return float(value)


def extract_expr(text: str) -> str | None:
    cleaned = text.replace("×", "*").replace("÷", "/")
    best = None
    for match in re.finditer(r"[0-9.+\-*/()\s]{3,}", cleaned):
        expr = re.sub(r"\s+", "", match.group(0))
        expr = expr.strip("+-*/")
        if not re.search(r"\d", expr) or not re.search(r"[-+*/]", expr):
            continue
        if safe_calc(expr) is None:
            continue
        if best is None or len(expr) > len(best):
            best = expr
    return best


def shift_date(text: str) -> str | None:
    match = re.search(
        r"(\d+)\s+days?\s+after\s+(\d{1,2})\s+([A-Za-z]+)\s+(\d{4})",
        text,
        re.I,
    )
    if not match:
        return None
    days = int(match.group(1))
    day = int(match.group(2))
    month = _MONTHS.get(match.group(3).lower())
    year = int(match.group(4))
    if month is None or days > 5000:
        return None
    try:
        found = date(year, month, day) + timedelta(days=days)
    except ValueError:
        return None
    return f"{found.day} {found.strftime('%B')} {found.year}"


def naive_shift_date(text: str) -> str | None:
    """The medium tier's calendar: add the day count and do not roll the month."""
    match = re.search(
        r"(\d+)\s+days?\s+after\s+(\d{1,2})\s+([A-Za-z]+)\s+(\d{4})",
        text,
        re.I,
    )
    if not match:
        return None
    day = int(match.group(2)) + int(match.group(1))
    month = match.group(3)
    year = match.group(4)
    return f"{day} {month} {year}"


def solve_word(text: str, *, full: bool) -> float | None:
    """Template arithmetic. ``full`` is the code tool and the large tier."""
    q = text.lower()
    nums = [float(x) for x in re.findall(r"\d+(?:\.\d+)?", q)]
    if len(nums) < 2:
        return None
    if "boxes of" in q and "returned" in q and len(nums) >= 3:
        return nums[0] * nums[1] - nums[2] if full else None
    if "each day" in q and "remain" in q and len(nums) >= 3:
        return nums[0] - nums[1] * nums[2] if full else None
    if "boxes of" in q:
        return nums[0] * nums[1]
    if "bought" in q and "more" in q:
        return nums[0] + nums[1]
    if "each" in q and "added" in q and len(nums) >= 3:
        return nums[0] * nums[1] + nums[2] if full else nums[0] * nums[1]
    return None


def code_tool(question: str) -> tuple[str | None, str]:
    expr = extract_expr(question)
    if expr is not None:
        value = safe_calc(expr)
        if value is None:
            return None, "The expression was rejected by the sandbox."
        shown = int(value) if value.is_integer() else round(value, 4)
        return str(shown), f"Sandbox evaluated {expr}."
    shifted = shift_date(question)
    if shifted:
        return shifted, "Calendar tool added the days, rolling the month when needed."
    value = solve_word(question, full=True)
    if value is not None:
        shown = int(value) if float(value).is_integer() else round(value, 4)
        return str(shown), "Sandbox evaluated the extracted arithmetic."
    return None, "No arithmetic, date, or table expression was safe to run."
