"""Token-level helpers for manipulating prefix expressions."""
import re
from typing import Any, Sequence

import numpy as np
from simplipy import SimpliPyEngine, normalize_variable_token
from simplipy.utils import is_numeric_string


def normalize_expression(tokens: Sequence[str | Any] | None) -> list[str] | None:
    """Canonical variable names, everything else verbatim -- a positional token walk.

    Until simplipy 0.13 this lived in simplipy as ``normalize_expression``; 0.14
    replaced that surface with ``to_expression``, which canonicalises through the
    engine's AC state (constants fold, an engine is required). This site's subject is
    the CONCRETE ground truth -- the recorded expression and its literal values must
    stay exactly as parsed -- so the positional walk moves here, to the consumer,
    built on the two per-token primitives simplipy keeps (``normalize_variable_token``,
    ``is_numeric_string``).
    """
    if tokens is None:
        return None
    normalized: list[str] = []
    for token in tokens:
        token_str = str(token)
        normalized_token, is_var = normalize_variable_token(token_str)
        normalized.append(normalized_token if is_var else token_str)
    return normalized


def normalize_skeleton(tokens: Sequence[str | Any] | None) -> list[str] | None:
    """The positional skeleton key: variables canonicalised, numerics masked.

    The decontamination / holdout matching key (same 0.14 provenance as
    ``normalize_expression`` above). simplipy's ``to_skeleton`` is NOT this: it
    re-runs the engine, so its skeleton depends on the loaded rule artifact --
    the wrong property for an exclusion key that must be stable across engine
    versions. Numerics are classified by the normative token grammar
    (``is_numeric_string``), never a bare ``float()`` probe: the reserved
    spellings (``inf``/``nan``/underscore groupings) pass through verbatim and can
    never compare equal to a genuinely numeric site.
    """
    if tokens is None:
        return None
    normalized: list[str] = []
    for token in tokens:
        token_str = str(token)
        normalized_token, is_var = normalize_variable_token(token_str)
        if is_var:
            normalized.append(normalized_token)
            continue
        if token_str in {"<constant>", "<c>"}:
            normalized.append("<constant>")
            continue
        if is_numeric_string(token_str):
            normalized.append("<constant>")
            continue
        normalized.append(token_str)
    return normalized


def substitute_constants(
    prefix_expression: list[str],
    values: list | np.ndarray,
    constants: list[str] | None = None,
    inplace: bool = False,
) -> list[str]:
    """Fill ``<constant>`` placeholders (and known constant names) with ``values``."""
    modified_prefix_expression = prefix_expression if inplace else prefix_expression.copy()

    constant_index = 0
    constants = [] if constants is None else list(constants)

    for i, token in enumerate(prefix_expression):
        if token == "<constant>" or re.match(r"C_\d+", token) or token in constants:
            modified_prefix_expression[i] = str(values[constant_index])
            constant_index += 1

    return modified_prefix_expression


def apply_variable_mapping(prefix_expression: list[str], variable_mapping: dict[str, str]) -> list[str]:
    """Return a new prefix expression with variables remapped via ``variable_mapping``."""
    return [variable_mapping.get(token, token) for token in prefix_expression]


def identify_constants(
    prefix_expression: list[str],
    constants: list[str] | None = None,
    inplace: bool = False,
    convert_numbers_to_constant: bool = True,
) -> tuple[list[str], list[str]]:
    """Rename ``<constant>`` tokens (optionally numeric literals) to ``C_i`` symbols."""
    modified_prefix_expression = prefix_expression if inplace else prefix_expression.copy()

    constant_index = 0
    constants = [] if constants is None else list(constants)

    for i, token in enumerate(prefix_expression):
        matches_constant = token == "<constant>" or (
            convert_numbers_to_constant and (re.match(r"C_\d+", token) or token.isnumeric())
        )
        if matches_constant:
            if len(constants) > constant_index:
                modified_prefix_expression[i] = constants[constant_index]
            else:
                modified_prefix_expression[i] = f"C_{constant_index}"
                constants.append(f"C_{constant_index}")
            constant_index += 1

    return modified_prefix_expression, constants


def flatten_nested_list(nested_list: list[Any] | Any, reverse: bool = False) -> list[str]:
    """Flatten a nested structure of lists into a flat list of tokens."""
    flat_list: list[str] = []
    stack: list[Any] = [nested_list]
    while stack:
        current = stack.pop()
        if isinstance(current, list):
            stack.extend(current)
        else:
            flat_list.append(current)
    if reverse:
        flat_list.reverse()
    return flat_list


#: Spellings outside an engine's vocabulary that are exact identities over it: SymPy's printer (``Abs``) and operators
#: of later engines (``logn`` as SymPy's ``log(u, b)``, ``cot``, ``acot``), as SymPy-printed pool files write them.
#: Each is rewritten only when the engine lacks the alias itself; the arity is the alias's own.
_ALIASES = {
    "Abs": (1, lambda a: ["abs", *a[0]]),
    "logn": (2, lambda a: ["/", "log", *a[1], "log", *a[0]]),     # logn(b, u) = log(u) / log(b)
    "cot": (1, lambda a: ["inv", "tan", *a[0]]),
    "acot": (1, lambda a: ["atan", "inv", *a[0]]),
}


def desugar_sqrt(tokens: list[str], operator_arity: dict[str, int]) -> list[str]:
    """Rewrite every ``sqrt`` call to the engine's spelling: ``sqrt u`` -> ``rootn u 2``, and every alias in
    ``_ALIASES`` the engine lacks to its exact identity over the engine's operators.

    Curated formulas (and SymPy's printer) spell the square root as ``sqrt(...)``, but the
    engine's vocabulary has no ``sqrt`` operator -- its parser is lenient with unknown
    function names and passes the bare token through, which every downstream prefix walk
    then rejects as malformed. Tokens other than ``sqrt`` and the aliases that are missing from
    ``operator_arity`` are treated as leaves, preserving the parser's lenient behavior
    (a genuinely alien token still fails downstream, with the same error as before).

    The rewrite is unconditional. A ground truth goes through :func:`spell_square_roots`
    instead, which keeps ``sqrt`` as written when the engine's config defines it.
    """

    def walk(index: int) -> tuple[list[str], int]:
        token = tokens[index]
        if token == "sqrt":
            sub, end = walk(index + 1)
            return ["rootn", *sub, "2"], end
        if token in _ALIASES and token not in operator_arity:
            arity, build = _ALIASES[token]
            args, end = [], index + 1
            for _ in range(arity):
                sub, end = walk(end)
                args.append(sub)
            return build(args), end
        out = [token]
        end = index + 1
        for _ in range(operator_arity.get(token, 0)):
            sub, end = walk(end)
            out.extend(sub)
        return out, end

    if not tokens:
        raise ValueError("sqrt desugaring consumed 0 of 0 tokens")
    out, end = walk(0)
    if end != len(tokens):
        raise ValueError(f"sqrt desugaring consumed {end} of {len(tokens)} tokens")
    return out


def written_arity(engine: Any) -> dict[str, int]:
    """The heads ``engine`` reads in an expression as written, with their arities.

    These are the engine's operators and the functions its config defines (a SimpliPy config's
    ``defined_functions:`` section, such as ``sqrt``). The engine reads, prices and evaluates a
    defined function at its own head, and its value is the definition's (``sqrt`` evaluates as
    ``rootn(u, 2)``). An engine whose config defines nothing, or a SimpliPy that predates the
    section, reads its operators only.
    """
    defined = getattr(engine, "defined_functions", None) or {}
    return {**engine.operator_arity, **{str(name): int(spec["arity"]) for name, spec in defined.items()}}


def spell_square_roots(tokens: list[str], operator_arity: dict[str, int]) -> list[str]:
    """``tokens`` with every ``sqrt u`` written ``rootn u 2``, unless the engine defines ``sqrt``.

    ``operator_arity`` is the engine's :func:`written_arity`. An engine that defines ``sqrt``
    reads the head as written, and the tokens come back as they are. An engine without the
    definition has no such head, and the root is written with the operator it has
    (:func:`desugar_sqrt`, which raises ``ValueError`` when its walk cannot place an argument).
    """
    if "sqrt" in operator_arity:
        return list(tokens)
    return desugar_sqrt(tokens, operator_arity)


def tagged_canonical(engine: SimpliPyEngine, expression: Sequence[str],
                     mode: str | None = None) -> list[str]:
    """The engine's canonical form of a concrete ``expression``, in the TAGGED dialect.

    This is ``simplify`` OPERATING IN the tagged dialect (dialect-preserving in
    simplipy >= 0.14), NOT a spelling conversion of the prefix-dialect canonical form.
    The two are different normal forms: measured over the curated catalogs
    (2026-08-22), 796 of 3,628 expressions canonicalize differently between the
    dialects -- then, exact-rational literal spellings (``1.4`` became ``<mul> 7 <div> 5
    </mul>``; since SimpliPy 0.16 a number is one token in both dialects) and negation
    distributed into bag sections. Under SimpliPy 0.16 (measured 2026-12-11) a negative power is
    the reciprocal of the positive power inside the product (``(1+2*v1)**(-3/2)`` is ``<mul> <div>
    pow <add> ... </add> 3/2 </mul>``), and ``exp(-(1+v1)**(-1))`` keeps ``neg`` in front of the
    reciprocal (``exp neg <mul> <div> <add> v1 1 </add> </mul>``). The v24 target contract (A3) names the
    tagged canonical, so the consumer must simplify IN the tagged dialect; converting
    the prefix canonical yields a different (equal-valued, differently-spelled) form.

    ``mode`` is the consumer's target-canon choice (owner ruling 2026-08-31: the tagged
    canonicalization follows the SAME configured canon as the prefix target -- a corpus
    whose targets are permissive-canonical is permissive-canonical in the tagged dialect
    too). ``None`` keeps the engine's default mode, byte-identical to the historical call.
    """
    if mode is None:
        return list(engine.simplify(engine.to_tagged(list(expression))))
    return list(engine.simplify(engine.to_tagged(list(expression)), mode=mode))
