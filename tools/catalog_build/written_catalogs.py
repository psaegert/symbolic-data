"""The formula catalogs no builder writes, written as their authors wrote them (owner 2026-11-26/27).

The release's hand-curated catalogs (the DSO, Feynman, FastSRB, SRSD, SOOSE and PhySO transcriptions and their
companions) carry the authors' formula as ``raw`` and the formula SimpliPy reads as ``prepared``. A prepared formula
must be the raw one with 1:1 renames only (as_written.py). For each entry this script

1. aligns the two as SimpliPy reads them (its infix reader, no rules): every name of the raw formula that is not pi or
   e must sit where the prepared formula has an input (its rename) or a number (a named constant, e.g. FastSRB's
   c = 2.99792458e8); everything else must be equal, pi and e excepted (written out as digits before 2026-11);
2. writes the raw formula with those renames (as_written.as_written) and keeps the entry's text where SimpliPy reads
   the same tree, else replaces ``prepared``. An entry whose prepared formula is not its raw formula's tree (sympy
   reordered or simplified it) takes the renames from its inputs' names;
3. gates every rewrite numerically (formula_gate: sympy reads the raw formula, SimpliPy the prepared one).

Only the entries' ``prepared`` lines change (and the catalog's version, paths.VERSIONS); every other byte stays.
Catalogs the builders write (build_formula_catalogs.py, build_erbench_catalogs.py) are written as written there.

    written_catalogs.py [--catalogs <symbolic-data>/assets/catalogs] [--dry-run] [--report PATH]
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import tokenize
from pathlib import Path
from typing import Any

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
import as_written as A  # noqa: E402  the authors' formula with 1:1 renames
import formula_gate  # noqa: E402  the numeric raw-vs-prepared check
import paths  # noqa: E402  the curated inputs and the version table

# the catalogs this script writes: the release's hand-curated formula catalogs (the builders write the others)
CATALOGS = ("constant", "feynman", "feynman-bonus", "fastsrb.v2", "jin", "keijzer", "korns", "koza", "livermore",
            "livermore2", "meier", "neat", "nguyen", "physo-astro", "poly", "soose-fc", "soose-nc", "soose-wc",
            "srsd-dummy", "vladislavleva")
# fastsrb.yaml is fastsrb@1 as published, kept byte-identical (fastsrb.v2.yaml holds the default version)
_PI = re.compile(r"^3\.14159265358979?3?$")
_E = re.compile(r"^2\.71828182845904?5?$")
_ASSIGN = re.compile(r"^\s*([A-Za-z_]\w*)\s*=\s*([-+0-9.eE]+)\s*$")
_PLACEHOLDER = "zq{}"


def authors_formula(raw: str) -> tuple[str, dict[str, str]]:
    """The formula a raw text states, and the constants it assigns: PhySO's 'rho0/((r/rs)*(1+r/rs)^2), rho0=0.984,
    rs=1.391' is the formula with rho0 and rs named; 'H^2(x) = H0^2*(...), x = 1+z, ...' states H^2 by its right side
    (x = 1 + z names the input, not a constant)."""
    if "=" not in raw:
        return raw, {}
    parts = [p.strip() for p in re.split(r",(?![^()]*\))", raw)]
    formula, constants = parts[0], {}
    for part in parts[1:]:
        m = _ASSIGN.match(part)
        if m:
            constants[m.group(1)] = m.group(2)
    if "=" in formula:
        formula = formula.split("=", 1)[1].strip()
    return formula, constants


def _leaves(formula: str, inputs: set[str]) -> list[str]:
    """The names of ``formula`` that are not function heads, pi or e (an input named e stays an input), in order."""
    out: list[str] = []
    text = A._SYMBOL.sub(lambda m: m.group(2), A._HARMONIC.sub(lambda m: f"harmonic({m.group(2)})", formula))
    toks = A._tokens(text)
    for i, t in enumerate(toks):
        call = i + 1 < len(toks) and toks[i + 1].string == "("
        if t.type == tokenize.NAME and not call and (t.string in inputs or t.string not in A.VALUES):
            if t.string not in out:
                out.append(t.string)
    return out


def _number(text: str) -> float | None:
    try:
        return float(text)
    except ValueError:
        return None


def _same_number(a: str, b: str) -> bool:
    x, y = _number(a), _number(b)
    return x is not None and x == y


def align(formula: str, prepared: str, engine, assigned: dict[str, str],
          inputs: set[str]) -> tuple[dict[str, str], dict[str, str]] | None:
    """The renames and named constants under which ``formula`` reads as the tree ``prepared`` reads as (pi and e may be
    digits in ``prepared``), or None where the two trees differ otherwise."""
    leaves = [n for n in _leaves(formula, inputs) if n not in assigned]
    holders = {n: _PLACEHOLDER.format(i) for i, n in enumerate(leaves)}
    back = {v: k for k, v in holders.items()}
    try:
        a = engine.read_infix(A.as_written(formula, holders, assigned).replace("^", "**"), mask_numbers=False)
        b = engine.read_infix(prepared.replace("^", "**"), mask_numbers=False)
    except Exception:
        return None
    if len(a) != len(b):
        return None
    renames: dict[str, str] = {}
    constants: dict[str, str] = {}
    for x, y in zip(a, b):
        if x in back:
            name = back[x]
            target = renames if re.fullmatch(r"v\d+", y) else constants if _number(y) is not None else None
            if target is None or (renames.get(name, y) != y) or (constants.get(name, y) != y):
                return None
            target[name] = y
        elif x == y or _same_number(x, y):
            continue
        elif (x == "np.pi" and _PI.match(y)) or (x == "np.e" and _E.match(y)):
            continue
        else:
            return None
    return renames, {**assigned, **constants}


def family_record(catalog: str, eq_id: str) -> dict[str, Any] | None:
    """The survey record a release member's raw formula comes from (patch_release_catalogs.FAMILIES: the authors'
    definition replaced the DSO transcription), whose input names are the raw formula's (Korns writes x0..x4)."""
    import patch_release_catalogs as R
    for tag, (name, ids) in R.FAMILIES.items():
        if name == catalog and eq_id in ids:
            return next(p for p in paths.final_problems() if p["set"] == tag and p["id"] == eq_id)
    return None


def rewrite(eq_id: str, entry: dict[str, Any], engine, known: dict[str, str] | None = None) -> dict[str, Any]:
    """The entry's prepared formula as written: {"prepared": new text or None (unchanged), "how": ..., "gate": ...}.
    ``known``: the named constants the catalog's aligned entries write (FastSRB's c, G, ...), for an entry that does
    not align."""
    formula, assigned = authors_formula(str(entry["raw"]))
    old = str(entry["prepared"])
    keys = sorted((k for k in entry["vars"] if k != "v0"), key=lambda k: int(k[1:]))
    aligned = align(formula, old, engine, assigned, {entry["vars"][k]["name"] for k in keys})
    if aligned is not None:
        renames, constants = aligned
        how = "aligned"
    else:                                   # sympy reordered or simplified it: the inputs' names give the renames
        record = family_record(str(entry.get("catalog")), eq_id)
        if record is not None:               # a member patch_release_catalogs took from its family set's record
            renames = A.renamed_inputs([v["name"] for v in record["variables"]])
            how = "from the family record's inputs"
        else:
            renames = {entry["vars"][k]["name"]: k for k in keys}
            how = "from the inputs' names"
        leaves = set(_leaves(formula, set(renames)))
        constants = {**{k: v for k, v in (known or {}).items() if k in leaves and k not in renames}, **assigned}
    new = A.as_written(formula, renames, constants)
    same = engine.read_infix(new.replace("^", "**"), mask_numbers=False) == \
        engine.read_infix(old.replace("^", "**"), mask_numbers=False)
    inverse = {v: k for k, v in renames.items()}
    names = [inverse.get(k, f"_unused_{k}") for k in keys]
    boxes = [formula_gate.box_of(entry["vars"][k]) for k in keys]
    result = formula_gate.compare(formula, names, new, boxes, {k: float(v) for k, v in constants.items()}, engine=engine)
    if result["ok"] is False and (entry.get("catalog"), eq_id) not in formula_gate.allowed():
        raise formula_gate.GateError(f"{eq_id}: {new!r} does not compute {formula!r} ({result})")
    return {"prepared": None if same else new, "how": how, "constants": constants, "gate": result}


def put_prepared(text: str, eq_id: str, new: str) -> str:
    """``text`` with entry ``eq_id``'s prepared line replaced (the rest of the file keeps its bytes)."""
    lines = text.splitlines(keepends=True)
    key = re.compile(r"^  (['\"]?)" + re.escape(eq_id) + r"\1:\s*$")
    start = next(i for i, ln in enumerate(lines) if key.match(ln))
    for j in range(start + 1, len(lines)):
        if re.match(r"^  \S|^\S", lines[j]):
            break
        if lines[j].startswith("    prepared:"):
            end = j + 1
            while end < len(lines) and lines[end].startswith("     "):
                end += 1                                    # a folded continuation of the old value (the next key: 4)
            dumped = yaml.safe_dump({"prepared": new}, width=float("inf"), allow_unicode=True)
            lines[j:end] = ["    " + line for line in dumped.splitlines(keepends=True)]
            return "".join(lines)
    raise KeyError(f"{eq_id}: no prepared line")


def set_version(text: str, version: int) -> str:
    return re.sub(r"(?m)^(  version: )(\d+)$", lambda m: f"{m.group(1)}{version}", text, count=1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--catalogs", default=str(paths.CATALOGS))
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--report", default=None, help="where the per-entry report goes (json)")
    a = ap.parse_args()
    from symbolic_data._evaluation import load_engine
    engine = load_engine(None)
    report: dict[str, Any] = {}
    for catalog in CATALOGS:
        path = Path(a.catalogs) / f"{catalog}.yaml"
        if not path.exists():
            continue
        text = path.read_text()
        doc = paths.load_yaml(path)
        changed, rows = [], {}
        known: dict[str, str] = {}                  # the named constants the aligned entries write, by name
        for entry in doc["expressions"].values():
            formula, assigned = authors_formula(str(entry["raw"]))
            inputs = {v["name"] for k, v in entry["vars"].items() if k != "v0"}
            aligned = align(formula, str(entry["prepared"]), engine, assigned, inputs)
            for name, value in (aligned[1] if aligned else {}).items():
                if known.setdefault(name, value) != value and float(known[name]) != float(value):
                    raise SystemExit(f"{catalog}: the constant {name} is written as {known[name]} and as {value}")
        for eq_id, entry in doc["expressions"].items():
            entry = {**entry, "catalog": catalog}
            row = rewrite(str(eq_id), entry, engine, known)
            rows[str(eq_id)] = {"how": row["how"], "changed": row["prepared"] is not None,
                                "constants": row["constants"], "gate": row["gate"],
                                **({"old": entry["prepared"], "new": row["prepared"]} if row["prepared"] else {})}
            if row["prepared"] is not None:
                text = put_prepared(text, str(eq_id), row["prepared"])
                changed.append(str(eq_id))
        name = doc["metadata"]["name"]
        version = int(doc["metadata"]["version"])
        if changed:
            want = paths.version_of(name)
            if want <= paths.used_version(name) and not a.dry_run:
                raise SystemExit(f"{catalog}: {len(changed)} prepared formulas change; paths.VERSIONS must name a "
                                 f"version above {paths.used_version(name)}, the latest published or used one")
            text = set_version(text, want)
            yaml.safe_load(text)                           # still a valid catalog
            if not a.dry_run:
                path.write_text(text)
        after = paths.version_of(name) if changed else version
        report[catalog] = {"entries": len(rows), "changed": changed, "version": (version, after), "entries_report": rows}
        print(f"{catalog:16s} {len(rows):4d} entries, {len(changed):3d} rewritten", flush=True)
    if a.report:
        Path(a.report).write_text(json.dumps(report, indent=1, default=str) + "\n")


if __name__ == "__main__":
    main()
