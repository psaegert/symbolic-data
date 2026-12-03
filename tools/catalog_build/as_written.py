"""Formulas as written (owner rulings 2026-11-26/27): a catalog's ``prepared`` formula is the authors' formula with 1:1
renames only.

The authors' formula (a catalog entry's ``raw``, a survey record's ``formula``) is rewritten token by token and nothing
else changes: no term is reordered, simplified, expanded or folded, and the authors' spacing and parentheses stay.
The renames are

* an input's name -> its catalog key (``x`` -> ``v1``); a value the benchmark draws per run -> its parameter name;
* a named constant -> its number (``G`` -> ``6.6743e-11``; the catalog carries a star and a note saying so);
* sympy's spellings SimpliPy reads otherwise: ``E`` (Euler's number) -> ``e``, ``Symbol('I')`` -> the input ``I``;
* sympy's argument order for the two-argument logarithm: ``log(u, b)`` -> ``logn(b, u)``, SimpliPy's defined
  function with the base first as numpy's ``np.emath.logn(n, x)`` (``log(u, E)`` -> ``log(u)``, sympy's own reading);
* a definition SimpliPy has no head for, the function's own definition: the harmonic sum
  ``Sum(1/i, (i, 1, n))`` -> ``harmonic(n)``.

``pi`` and ``e`` stay names. Function heads stay as the authors spell them: SimpliPy 0.15 reads the aliases (Abs, ln,
arcsin, pow, div, ...) and the defined functions (sqrt, cot, acot, sec, csc, logn, ...) at their own head, so a formula is
priced as written (a fraction costs its division, ``1/c`` stays a value, a decimal costs its value). A formula with a
head SimpliPy cannot read (Piecewise, hyper, ...) or a name that is neither an input nor a known constant raises
:class:`NotWritable`.
"""
from __future__ import annotations

import io
import re
import tokenize
from typing import Mapping

# The heads SimpliPy 0.15 reads (acj-4-llm_0.15's operators, their aliases and the config's defined functions);
# tests/test_as_written.py checks the set against the engine.
OPERATORS = frozenset({
    "abs", "inv", "neg", "pow", "rootn", "sin", "cos", "tan", "asin", "acos", "atan", "sinh", "cosh", "tanh", "asinh",
    "acosh", "atanh", "exp", "log", "floor", "ceil", "erf", "erfc", "harmonic", "max", "min", "mod", "atan2",
    "besselj", "bessely", "besseli", "besselk"})
ALIASES = frozenset({"Abs", "Max", "Min", "Mod", "arccos", "arccosh", "arcsin", "arcsinh", "arctan", "arctan2",
                     "arctanh", "ceiling", "div", "inverse", "iv", "jv", "kv", "ln", "power", "yv"})
DEFINED = frozenset({"sqrt", "cot", "acot", "sec", "csc", "asec", "acsc", "logn"})
READABLE = OPERATORS | ALIASES | DEFINED
# names that are values, not inputs: sympy's E is Euler's number (SimpliPy reads `e`); pi and e stay as written
VALUES = {"pi": "pi", "e": "e", "E": "e"}

_SYMBOL = re.compile(r"""Symbol\(\s*(['"])([A-Za-z_]\w*)\1\s*\)""")
_HARMONIC = re.compile(r"Sum\(\s*1\s*/\s*([A-Za-z_]\w*)\s*,\s*\(\s*\1\s*,\s*1\s*,\s*([A-Za-z_]\w*)\s*\)\s*\)")


class NotWritable(ValueError):
    """A formula that cannot be written in SimpliPy's infix by renames alone (a head it lacks, an unknown name)."""


def _number(value: float) -> str:
    text = repr(float(value))
    return f"({text})" if text.startswith("-") else text


def _tokens(text: str) -> list[tokenize.TokenInfo]:
    try:
        return [t for t in tokenize.generate_tokens(io.StringIO(text).readline)
                if t.type not in (tokenize.NEWLINE, tokenize.NL, tokenize.ENDMARKER, tokenize.INDENT, tokenize.DEDENT)]
    except (tokenize.TokenError, IndentationError, SyntaxError) as exc:
        raise NotWritable(f"not a formula: {text[:80]!r} ({exc})") from exc


def _offsets(text: str) -> list[int]:
    starts, pos = [0], 0
    for line in text.splitlines(keepends=True):
        pos += len(line)
        starts.append(pos)
    return starts


def _close(toks: list[tokenize.TokenInfo], i: int) -> tuple[int, list[int]]:
    """The index of the parenthesis closing the one at ``toks[i]``, and the indices of its top-level commas."""
    depth, commas = 0, []
    for j in range(i, len(toks)):
        s = toks[j].string
        if s in "([{":
            depth += 1
        elif s in ")]}":
            depth -= 1
            if depth == 0:
                return j, commas
        elif s == "," and depth == 1:
            commas.append(j)
    raise NotWritable("unbalanced parentheses")


def _logs(text: str) -> str:
    """Every two-argument ``log(u, b)`` written base first, ``logn(b, u)`` (SimpliPy 0.15), and ``log(u)`` for b = E."""
    while True:
        toks = _tokens(text)
        lines = _offsets(text)
        at = None
        for i, t in enumerate(toks[:-1]):
            if t.type == tokenize.NAME and t.string in ("log", "ln") and toks[i + 1].string == "(":
                end, commas = _close(toks, i + 1)
                if len(commas) == 1:
                    at = (i, end, commas[0])
                    break
                if len(commas) > 1:
                    raise NotWritable(f"log with {len(commas) + 1} arguments")
        if at is None:
            return text
        i, end, comma = at

        def pos(tok, start=True):
            row, col = tok.start if start else tok.end
            return lines[row - 1] + col
        head = text[pos(toks[i]):pos(toks[i], False)]
        arg = text[pos(toks[i + 2]):pos(toks[comma - 1], False)]
        base = text[pos(toks[comma + 1]):pos(toks[end - 1], False)].strip()
        new = f"{head}({arg})" if base == "E" else f"logn({base}, {arg})"
        text = text[:pos(toks[i])] + new + text[pos(toks[end], False):]


def as_written(formula: str, renames: Mapping[str, str], constants: Mapping[str, float | str] | None = None) -> str:
    """``formula`` with its names renamed and nothing else changed.

    ``renames`` maps the formula's input (and per-run value) names to the names they take; ``constants`` maps a named
    constant to its number (a float, or the text of the number as a benchmark writes it). Returns the formula's text
    with each renamed token replaced in place."""
    constants = dict(constants or {})
    text = _HARMONIC.sub(lambda m: f"harmonic({m.group(2)})", formula)
    text = _SYMBOL.sub(lambda m: m.group(2), text)
    text = _logs(text)
    toks = _tokens(text)
    lines = _offsets(text)
    out, last = [], 0
    for i, t in enumerate(toks):
        if t.type == tokenize.OP and t.string not in ("+", "-", "*", "/", "**", "^", "(", ")", ",", "."):
            raise NotWritable(f"operator {t.string!r} in {formula[:80]!r}")
        if t.type != tokenize.NAME:
            continue
        call = i + 1 < len(toks) and toks[i + 1].string == "("
        name = t.string
        if call:
            if name not in READABLE:
                raise NotWritable(f"SimpliPy has no head {name!r} ({formula[:80]!r})")
            continue
        if name in renames:
            new = renames[name]
        elif name in constants:
            value = constants[name]
            new = value if isinstance(value, str) else _number(value)
        elif name in VALUES:
            new = VALUES[name]
        else:
            raise NotWritable(f"unknown name {name!r} in {formula[:80]!r}")
        start = lines[t.start[0] - 1] + t.start[1]
        end = lines[t.end[0] - 1] + t.end[1]
        out.append(text[last:start])
        out.append(new)
        last = end
    out.append(text[last:])
    return "".join(out)


def renamed_inputs(names: list[str]) -> dict[str, str]:
    """The inputs' renames: the i-th name -> ``v<i>`` (a repeated name keeps its first key)."""
    out: dict[str, str] = {}
    for i, name in enumerate(names):
        out.setdefault(name, f"v{i + 1}")
    return out
