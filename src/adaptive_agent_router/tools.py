"""Tool registry and built-in tools for the agent runtime.

Tools are plain callables with a JSON-schema-ish signature, a timeout budget
and structured results — the same shape a function-calling LLM would emit.
"""
from __future__ import annotations

import ast
import operator
import re
from dataclasses import dataclass
from typing import Any, Callable

from .retrieval import HybridRetriever


@dataclass
class ToolSpec:
    name: str
    description: str
    parameters: dict[str, str]
    fn: Callable[..., Any]
    timeout_ms: float = 2000.0


class ToolRegistry:
    def __init__(self) -> None:
        self._tools: dict[str, ToolSpec] = {}

    def register(self, spec: ToolSpec) -> None:
        if spec.name in self._tools:
            raise ValueError(f"duplicate tool: {spec.name}")
        self._tools[spec.name] = spec

    def get(self, name: str) -> ToolSpec:
        if name not in self._tools:
            raise KeyError(f"unknown tool: {name}")
        return self._tools[name]

    def names(self) -> list[str]:
        return sorted(self._tools)

    def schemas(self) -> list[dict[str, Any]]:
        return [
            {"name": t.name, "description": t.description, "parameters": t.parameters}
            for t in self._tools.values()
        ]


# --- calculator: safe AST evaluation, no eval() ---------------------------
_OPS = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.Div: operator.truediv, ast.Pow: operator.pow, ast.Mod: operator.mod,
    ast.USub: operator.neg, ast.UAdd: operator.pos,
}


def _eval_node(node: ast.AST) -> float:
    if isinstance(node, ast.Expression):
        return _eval_node(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return float(node.value)
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval_node(node.left), _eval_node(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval_node(node.operand))
    raise ValueError(f"unsupported expression element: {type(node).__name__}")


def calculator(expression: str) -> dict[str, Any]:
    cleaned = expression.replace(",", "").replace("£", "").replace("$", "").replace("%", "/100")
    if not re.fullmatch(r"[0-9.+\-*/() ]+", cleaned):
        raise ValueError("expression contains unsupported characters")
    value = _eval_node(ast.parse(cleaned, mode="eval"))
    return {"expression": expression, "result": round(value, 6)}


# --- unit conversion --------------------------------------------------------
_FACTORS = {  # to base unit
    ("km", "mile"): 0.621371, ("mile", "km"): 1.60934,
    ("kg", "lb"): 2.20462, ("lb", "kg"): 0.453592,
    ("c", "f"): None, ("f", "c"): None,  # affine, handled below
}


def unit_convert(value: float, from_unit: str, to_unit: str) -> dict[str, Any]:
    key = (from_unit.lower(), to_unit.lower())
    if key == ("c", "f"):
        result = value * 9 / 5 + 32
    elif key == ("f", "c"):
        result = (value - 32) * 5 / 9
    elif key in _FACTORS and _FACTORS[key] is not None:
        result = value * _FACTORS[key]  # type: ignore[operator]
    else:
        raise ValueError(f"unsupported conversion {from_unit}->{to_unit}")
    return {"value": value, "from": from_unit, "to": to_unit, "result": round(result, 6)}


def build_default_registry(retriever: HybridRetriever) -> ToolRegistry:
    registry = ToolRegistry()
    registry.register(ToolSpec(
        name="calculator",
        description="Evaluate an arithmetic expression exactly.",
        parameters={"expression": "string, e.g. '1450 * 0.07 + 320'"},
        fn=calculator,
    ))
    registry.register(ToolSpec(
        name="unit_convert",
        description="Convert between km/mile, kg/lb, Celsius/Fahrenheit.",
        parameters={"value": "number", "from_unit": "string", "to_unit": "string"},
        fn=unit_convert,
    ))
    registry.register(ToolSpec(
        name="corpus_search",
        description="Search the document corpus and return cited snippets.",
        parameters={"query": "string", "top_k": "integer (default 3)"},
        fn=lambda query, top_k=3: [
            {"doc_id": r.document.doc_id, "title": r.document.title,
             "snippet": " ".join(r.document.text.split()[:30]), "score": round(r.score, 4)}
            for r in retriever.search(query, top_k=top_k)
        ],
    ))
    return registry
