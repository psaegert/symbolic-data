"""Variable names and operand order read from an expression's structure.

:func:`canonical_spelling` writes a prefix expression with its variables named ``x1, x2, ...`` and the operands of every
sum and product ordered by the structure alone. Two expressions that differ only in their variable names, in the order of
the operands of ``+`` and ``*``, or in ``a - b`` for ``a + neg b`` and ``a / b`` for ``a * inv b``, get the same tokens.

The names come from colour refinement: every variable starts with the same colour; in each round it takes the colour of
all the places it stands in (the operators above it and the operands beside them), until no class of equally coloured
variables splits any more. Where a class with several variables is left, one of them is set apart and the refinement
goes on. Every choice inside a class is tried, unless a symmetry of the expression that leaves the colours alone carries
an earlier choice to it, and the smallest labelled expression wins. Symmetries are found by comparing complete labellings:
two that give the same labelled expression map its variables onto each other. Variables that can be exchanged one pair at
a time, like the terms of a plain sum, are ordered at once.
"""
from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence

# Complete labellings tried for one expression. An expression needs more only when many variables look alike and are
# not exchangeable; it raises LabellingTooLarge, which the holdout check answers by holding the draw out.
MAX_LABELLINGS = 2000


class LabellingTooLarge(ValueError):
    """The expression has more ways to order its look-alike variables than MAX_LABELLINGS."""


def is_variable(token: str) -> bool:
    return token.startswith("x") and token[1:].isdigit()


def _digest(*parts: str) -> str:
    return hashlib.blake2b("\0".join(parts).encode(), digest_size=12).hexdigest()


class _Node:
    """``operator`` with ``children``; the operands of ``+`` and ``*`` are unordered and flattened. A leaf has no
    children and carries its token."""
    __slots__ = ("operator", "children", "unordered")

    def __init__(self, operator: str, children: list["_Node"], unordered: bool = False) -> None:
        self.operator = operator
        self.children = children
        self.unordered = unordered


def _parse(tokens: Sequence[str], arity: Mapping[str, int]) -> _Node:
    """The expression with ``a - b`` read as a sum with a negated operand and ``a / b`` as a product with an inverted
    one, so that the spelling of a sum or a product (which depends on the order of its operands) leaves no trace."""
    position = 0

    def gather(operator: str, operands: list[_Node]) -> _Node:
        flat: list[_Node] = []
        for operand in operands:
            flat.extend(operand.children if operand.operator == operator and operand.unordered else [operand])
        return _Node(operator, flat, unordered=True)

    def negated(node: _Node) -> _Node:
        if node.operator == "neg":
            return node.children[0]
        if node.operator == "+":
            return gather("+", [negated(child) for child in node.children])
        return _Node("neg", [node])

    def inverted(node: _Node) -> _Node:
        if node.operator == "inv":
            return node.children[0]
        if node.operator == "neg":
            return negated(inverted(node.children[0]))
        if node.operator == "*":
            return gather("*", [inverted(child) for child in node.children])
        return _Node("inv", [node])

    def product(operands: list[_Node]) -> _Node:
        # a sign belongs to the whole product, whichever factor it was written on
        negative = sum(operand.operator == "neg" for operand in operands) % 2
        bare = gather("*", [operand.children[0] if operand.operator == "neg" else operand for operand in operands])
        return _Node("neg", [bare]) if negative else bare

    def walk() -> _Node:
        nonlocal position
        token = tokens[position]
        position += 1
        operands = [walk() for _ in range(arity.get(token, 0))]
        if token == "+":
            return gather("+", operands)
        if token == "-" and len(operands) == 2:
            return gather("+", [operands[0], negated(operands[1])])
        if token == "neg":
            return negated(operands[0])
        if token == "*":
            return product(operands)
        if token == "/":
            return product([operands[0], inverted(operands[1])])
        if token == "inv":
            return inverted(operands[0])
        return _Node(token, operands)

    root = walk()
    if position != len(tokens):
        raise ValueError("not a single prefix expression")
    return root


def _colour_of(node: _Node, colour: Mapping[str, str], memo: dict[int, str]) -> str:
    """The colour of a subtree under the variables' colours."""
    if not node.children:
        value = _digest("v", colour[node.operator]) if node.operator in colour else _digest("t", node.operator)
    else:
        below = [_colour_of(child, colour, memo) for child in node.children]
        value = _digest("n", node.operator, *(sorted(below) if node.unordered else below))
    memo[id(node)] = value
    return value


def _refine(root: _Node, colour: dict[str, str]) -> dict[str, str]:
    """Split the classes of equally coloured variables by the places they stand in, until none splits."""
    classes = len(set(colour.values()))
    while True:
        memo: dict[int, str] = {}
        _colour_of(root, colour, memo)
        places: dict[str, list[str]] = {variable: [] for variable in colour}
        stack = [(root, "")]
        while stack:
            node, above = stack.pop()
            if not node.children:
                if node.operator in places:
                    places[node.operator].append(above)
                continue
            here = _digest("p", above, node.operator, memo[id(node)])
            for index, child in enumerate(node.children):
                stack.append((child, here if node.unordered else _digest("i", here, str(index))))
        colour = {variable: _digest("c", colour[variable], *sorted(where)) for variable, where in places.items()}
        found = len(set(colour.values()))
        if found == classes:
            return colour
        classes = found


def _split(root: _Node, colour: dict[str, str]) -> list[list[str]]:
    """The classes that still hold several variables, smallest first."""
    classes: dict[str, list[str]] = {}
    for variable, value in colour.items():
        classes.setdefault(value, []).append(variable)
    return [members for _, members in sorted(classes.items(), key=lambda item: (len(item[1]), item[0]))
            if len(members) > 1]


def structural_labels(tokens: Sequence[str], arity: Mapping[str, int]) -> dict[str, str]:
    """A new name ``x1, x2, ...`` for every variable, read from the structure alone."""
    return _labels(_parse(tokens, arity), {token for token in tokens if is_variable(token)})


def _labels(root: _Node, names_used: set[str]) -> dict[str, str]:
    variables = sorted(names_used)
    tried = 0

    def apart(colour: dict[str, str], variable: str) -> dict[str, str]:
        return _refine(root, {**colour, variable: _digest("a", colour[variable])})

    def finish(colour: dict[str, str]) -> tuple[str, dict[str, str]]:
        """Any complete labelling below ``colour``, and the text of the expression under it."""
        nonlocal tried
        tried += 1
        if tried > MAX_LABELLINGS:
            raise LabellingTooLarge(f"more than {MAX_LABELLINGS} orders of look-alike variables")
        while tied := _split(root, colour):
            colour = apart(colour, tied[0][0])
        ranked = {variable: f"x{index + 1}" for index, variable in enumerate(sorted(colour, key=colour.__getitem__))}
        return _colour_of(root, ranked, {}), ranked

    names = {variable: variable for variable in variables}
    written = _colour_of(root, names, {})

    def twins(members: list[str]) -> bool:
        first = members[0]
        return all(_colour_of(root, {**names, first: other, other: first}, {}) == written for other in members[1:])

    def search(colour: dict[str, str]) -> tuple[str, dict[str, str]]:
        tied = _split(root, colour)
        while tied and twins(tied[0]):
            # any two of them can be exchanged alone: every order is as good as another
            colour = _refine(root, {**colour, **{variable: _digest("t", colour[variable], str(index))
                                                 for index, variable in enumerate(tied[0])}})
            tied = _split(root, colour)
        if not tied:
            return finish(colour)
        best: tuple[str, dict[str, str]] | None = None
        known: dict[str, dict[str, str]] = {}       # labelled expression -> the first complete labelling that gave it
        orbit = {variable: variable for variable in colour}

        def representative(variable: str) -> str:
            while orbit[variable] != variable:
                variable = orbit[variable]
            return variable

        def compare(text: str, labels: dict[str, str]) -> None:
            """Join what the symmetry between ``labels`` and an earlier labelling of the same text exchanges, if it
            leaves this node's colours alone."""
            earlier = known.setdefault(text, labels)
            if earlier is labels:
                return
            named = {label: variable for variable, label in labels.items()}
            image = {variable: named[label] for variable, label in earlier.items()}
            if all(colour[variable] == colour[other] for variable, other in image.items()):
                for variable, other in image.items():
                    orbit[representative(other)] = representative(variable)

        explored: list[str] = []
        for variable in tied[0]:
            branch = apart(colour, variable)
            compare(*finish(branch))
            if representative(variable) in {representative(other) for other in explored}:
                continue        # a symmetry carries an earlier choice to this one
            explored.append(variable)
            found = search(branch)
            compare(*found)
            if best is None or found[0] < best[0]:
                best = found
        assert best is not None
        return best

    if not variables:
        return {}
    return search(_refine(root, {variable: "" for variable in variables}))[1]


def canonical_spelling(tokens: Sequence[str], arity: Mapping[str, int]) -> list[str]:
    """``tokens`` with its variables named by :func:`structural_labels` and the operands of every sum and product in the
    order of their structure under these names; differences and quotients are written with ``neg`` and ``inv``."""
    root = _parse(tokens, arity)
    labels = _labels(root, {token for token in tokens if is_variable(token)})
    colours: dict[int, str] = {}
    _colour_of(root, labels, colours)
    written: list[str] = []
    stack = [root]
    while stack:
        node = stack.pop()
        if not node.children:
            written.append(labels.get(node.operator, node.operator))
            continue
        children = sorted(node.children, key=lambda child: colours[id(child)]) if node.unordered else node.children
        written.extend([node.operator] * (len(children) - 1 if node.unordered else 1))
        stack.extend(reversed(children))
    return written
