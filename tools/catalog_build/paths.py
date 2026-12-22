"""Where the catalog builders read their inputs and write their outputs.

The inputs are the curated records of srbf's benchmark survey (catalog-prep): one record per problem
with its formula, constants, input distributions and source (final_problems.json), each benchmark set's name and
sources (sets.json), the authors' test specifications (testspecs.json) and the frozen 1,024-problem subsamples
(frozen/), and for the data sets each dataset's files, sha256, columns and split as published (data_sets.json). They
are vendored, compressed and with local paths removed, in assets/upstream/catalog-prep; SYMBOLIC_DATA_CATALOG_PREP
points the builders at another copy (a directory holding the same files, plain or .gz, or the survey's working tree
with sets/<tag>.json). Downloads are cached in SYMBOLIC_DATA_BUILD_CACHE (default
~/.cache/symbolic-data/catalog-build).

The data sets' files (1.1 GB, most of them under their authors' licenses) are not vendored: a record names each file
by its place in the survey's working copy (``catalog-prep/raw/<set>/...``), its source URL and its sha256, and
SYMBOLIC_DATA_CATALOG_RAW points at a folder holding them (default: the cache's raw/). The data catalogs are built
into DATA_BUILD (git-ignored) and published to Hugging Face only.
"""
from __future__ import annotations

import gzip
import json
import os
import re
from functools import lru_cache
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[2]
PREP = Path(os.environ.get("SYMBOLIC_DATA_CATALOG_PREP") or REPO / "assets/upstream/catalog-prep")
CACHE = Path(os.environ.get("SYMBOLIC_DATA_BUILD_CACHE") or Path.home() / ".cache/symbolic-data/catalog-build")
CATALOGS = REPO / "assets/catalogs"
RAW = Path(os.environ.get("SYMBOLIC_DATA_CATALOG_RAW") or CACHE / "raw")
DATA_BUILD = REPO / "build/data-catalogs"


def _read(name: str) -> Any:
    for path, op in ((PREP / f"{name}.gz", gzip.open), (PREP / name, open)):
        if path.exists():
            with op(path, "rt", encoding="utf-8") as fh:
                return json.load(fh)
    raise FileNotFoundError(f"{name}(.gz) not in {PREP}")


@lru_cache(maxsize=1)
def additions() -> dict[str, Any]:
    """The sets added after the survey (the benchmark audit: LLM-SR's oscillators, the Bayesian machine scientist's
    Rössler experiment, Brum et al.'s dynamical systems), in the survey's record format: ``sets`` (tag -> data set
    record) and ``problems``. Vendored next to the survey's records (additions_2026-11.json)."""
    path = Path(__file__).resolve().parents[2] / "assets/upstream/catalog-prep/additions_2026-11.json"
    return json.loads(path.read_text()) if path.exists() else {"sets": {}, "problems": []}


@lru_cache(maxsize=1)
def final_problems() -> list[dict[str, Any]]:
    """Every problem record (``set``, ``id``, ``kind`` F/D, ``unit``, ``formula``, ``variables``, ...), the survey's
    and the additions'."""
    return _read("final_problems.json")["problems"] + additions()["problems"]


@lru_cache(maxsize=None)
def set_record(tag: str) -> dict[str, Any]:
    """A benchmark set's record (``name``, ``kind``, ``sources``, ...)."""
    if tag in additions()["sets"]:
        return additions()["sets"][tag]
    if (PREP / "sets").is_dir():
        with open(PREP / "sets" / f"{tag}.json", encoding="utf-8") as fh:
            return json.load(fh)
    return _sets()[tag] if tag in _sets() else _data_sets()[tag]


@lru_cache(maxsize=1)
def _sets() -> dict[str, dict[str, Any]]:
    return _read("sets.json")


def set_tags() -> set[str]:
    """The tags of every recorded set."""
    if (PREP / "sets").is_dir():
        return {p.stem for p in (PREP / "sets").glob("*.json")} | set(additions()["sets"])
    return set(_sets()) | set(_data_sets())


@lru_cache(maxsize=None)
def data_set_record(tag: str) -> dict[str, Any]:
    """A data set's full record: its ``datasets`` (files, sha256, columns, split as published) and notes."""
    if (PREP / "sets").is_dir():
        return set_record(tag)
    return _data_sets()[tag]


@lru_cache(maxsize=1)
def _data_sets() -> dict[str, dict[str, Any]]:
    return {**_read("data_sets.json"), **additions()["sets"]}


@lru_cache(maxsize=1)
def licenses() -> dict[str, dict[str, Any]]:
    """The license pass, by catalog (tags/licenses.json): ``license``, ``redistribute`` (``yes``, ``yes, these
    members``, ``yes, share-alike repo``, ``yes, restricted repo``, ``no``) and, for a catalog whose datasets differ,
    ``members``: per problem its ``license`` and ``share`` (``yes``, ``share-alike``, ``restricted``, ``no``, with the
    ``reason``). Restricted data (non-commercial terms, or no license) also name their ``terms``."""
    with open(Path(__file__).resolve().parent / "tags" / "licenses.json", encoding="utf-8") as fh:
        return {r["catalog"]: r for r in json.load(fh)}


# Data under non-commercial terms or with no license are republished, with this statement, in the
# restricted repo; a rights holder who objects has them removed.
REMOVAL = ("If you hold rights to these data and object to their republication, open an issue at "
           "https://github.com/psaegert/symbolic-data and they will be removed.")


def statement(source: str, terms: str) -> str:
    """Why srbf republishes restricted data, where they come from and on what terms."""
    return (f"srbf republishes these data unchanged so that every run uses exactly the same bytes, pinned by sha256, "
            f"and does not depend on a third-party host that may change, move or disappear. Source: {source}. Terms at "
            f"the source: {terms}. {REMOVAL}")


# The version a builder writes for a catalog whose problems changed after a version of it was used (the frozen-draw
# renders and acceptance runs read version 1 of the 2026-11 catalogs; none of these is published yet): one above the
# latest published or used version (the benchmark audit). A catalog not listed is at version 1.
VERSIONS = {
    # problem definitions changed: ranges flipped to the code's or data's, records fixed, compilations kept whole
    "ai-hilbert-problem-set": 2, "dso-benchmark-registry": 2, "dgsr-additional-feynman": 2,
    "dgsr-feynman-d-2-d-5-subsets": 2, "hep-llm-sr-angular-distribution-problems": 2,
    "heuristiclab-regression-instance-providers": 2, "kan-feynman-no-units-subset": 2,
    "physo-astrophysical-case-studies": 2, "rsrm-constant-optimization-benchmark": 2,
    "shape-constrained-sr-synthetic": 2,
    # FeynmanBonus6 squares epsilon, as its authors do (version 2 is published)
    "scrbenchmark": 3,
    # compilations that now follow their own code or data; heuristiclab is at 2 already
    "gp-benchmarks-sr-table": 2, "erbench-public-legacy-formulas": 2,
    # pinned points changed (AutoRA's Weber-Fechner keeps S1 <= S2; cp3-bench F7's y on the CSV's grid)
    "autora-synthetic-behavioural-science-models-points": 2, "cp3-bench-standard-tuning-datasets-points": 2,
    # data catalogs whose problems changed (cp3-bench's three corrected formulas; PhyE2E's plasma datasets left out)
    "cp3-bench": 2, "phye2e-space-physics": 2,
    # PhySO's expansion law on x = 1 + z (the audit); its formula as written (below) keeps this version
    "physo-astro": 3,
    # formulas as written: a prepared formula that changes takes its catalog one version above
    # the latest published or rendered one (tags/versions_in_use.json); written_catalogs.py and the builders
    "feynman": 3, "feynman-bonus": 3, "fastsrb": 4, "keijzer": 3, "korns": 3, "poly": 3,
    # III.9.52 squares its factor, as SRSD's data do (version 3 is published)
    "srsd-dummy": 4,
    "erbench-syneq": 3, "erbench-phybench": 3, "erbench-densities": 3, "erbench-oeis": 3,
    # sympy's log(u, b) as SimpliPy 0.15's logn(b, u): version 3 was read by a render with the old spelling
    "erbench-eponymous": 4,
    # the 2026-11 formula catalogs whose prepared formulas changed (all read at version 1 by the frozen-draw renders)
    "ai-feynman-2-0-modular-equations": 2, "ai-feynman-database-100-main-equations": 2,
    "bms-synthetic-prior-expression-and-bessel-functions": 2, "chen-luo-jiang-block-building-test-cases": 2,
    "cvgp-trigonometric-control-variable-datasets": 2, "ddrsr-simple-test-and-complex-test": 2,
    "decomposable-nsr-synthetic-e1-e13": 2, "dgsr-synthetic-d-12": 2, "e2e-in-domain-synthetic-validation-set": 2,
    "eql-cart-pendulum": 2, "eql-formulas-f-1-f-4-and-division-formula": 2, "eql-pendulum-vector-field": 2,
    "eql-robotic-arm-forward-kinematics": 2, "errless-synthetic-posterior-set": 2, "esr-cosmology-datasets": 2,
    "friedman-functions": 2, "friedman-random-function-generator-instances": 2, "geobench": 2,
    "gfn-sr-noisy-near-twin-set": 2, "gsr-symset": 2, "heuristiclab-physics-instances": 2,
    "hierbosss-single-atom-catalysis-and-synthetic-polynomial": 2, "kan-toy-functions": 2,
    "kim-et-al-eql-benchmark-functions": 2, "knowledge-integration-newtonian-cases": 2,
    "lasr-noisy-feynman-with-distractors": 2, "lasr-synthetic-equations": 2, "llm-lex-random-mathematica-functions": 2,
    "nsrwh-only-five-variables-nc": 2, "nsrwh-only-five-variables-wc": 2, "nsrwh-train-nc": 2, "nsrwh-train-wc": 2,
    "phye2e-llm-generated-synthetic-formulas": 2, "pse-high-dimensional-distractor-set": 2,
    "pysr-empiricalbench-formulas": 2, "reproduction-bias-not-included-test-sets": 2, "rils-rols-random-instances": 2,
    "scimed-settling-sphere-configurations": 2, "sym-q-ai-feynman-with-drift-terms": 2, "symantic-synthetic-set": 2,
    "symbolicgpt-bivariate-set": 2, "symbolicgpt-test-sets": 2, "symformer-in-domain-synthetic-evaluation": 2,
    "symtree-benchmark-functions": 2, "torchsisso-synthetic-expressions": 2,
    "keijzer-points": 2,
}


def version_of(catalog: str) -> int:
    return VERSIONS.get(catalog, 1)


def used_version(catalog: str) -> int:
    """The latest version of ``catalog`` that is published or was read by a frozen-draw render (tags/versions_in_use.json);
    0 for a catalog never published or rendered. A catalog whose problems change needs a version above it."""
    row = versions_in_use().get(catalog) or {}
    return max(int(row.get("published") or 0), int(row.get("rendered") or 0))


@lru_cache(maxsize=1)
def versions_in_use() -> dict[str, dict[str, int | None]]:
    """catalog -> its latest ``published`` version (Hugging Face) and latest ``rendered`` one (frozen-draw renders)."""
    with open(Path(__file__).resolve().parent / "tags" / "versions_in_use.json", encoding="utf-8") as fh:
        return json.load(fh)["catalogs"]


# The environment the data catalogs are built in: CSV parsing differs between pandas versions in the last digit, so a
# rebuild with another pandas writes other bytes (pyproject's ``build`` extra pins it). Recorded in every data catalog's
# metadata and the build reports; a build with another pandas stops unless SYMBOLIC_DATA_ANY_PANDAS=1.
BUILD_PANDAS = "3.0.5"


def build_environment() -> dict[str, str]:
    """The versions that decide a data catalog's bytes (python, numpy, pandas, simplipy, symbolic-data's source)."""
    import platform
    import numpy
    import pandas
    try:
        import simplipy
        simplipy_version = simplipy.__version__
    except Exception:                                     # pragma: no cover
        simplipy_version = "unavailable"
    return {"python": platform.python_version(), "numpy": numpy.__version__, "pandas": pandas.__version__,
            "simplipy": simplipy_version}


def check_build_environment() -> dict[str, str]:
    env = build_environment()
    if env["pandas"] != BUILD_PANDAS and os.environ.get("SYMBOLIC_DATA_ANY_PANDAS") != "1":
        raise SystemExit(f"data catalogs are built with pandas {BUILD_PANDAS} (pip install -e .[build]); this is pandas "
                         f"{env['pandas']}, whose CSV parsing may differ in the last digit. Set SYMBOLIC_DATA_ANY_PANDAS=1 "
                         "to build anyway.")
    return env


@lru_cache(maxsize=1)
def dropped() -> dict[str, dict[str, Any]]:
    """What srbf's release leaves out by rule (tags/dropped.json), by catalog: the whole catalog (``members`` null) or
    the listed problems of it, each with its public ``reason`` (scope: y = f(x) on one data set; formulas as their
    authors wrote them; a formula that yields no usable data as written, and a small set that needs an operator
    SimpliPy lacks). The builders skip what it names, and count_release lists it."""
    with open(Path(__file__).resolve().parent / "tags" / "dropped.json", encoding="utf-8") as fh:
        rows = json.load(fh)
    out = {r["catalog"]: r for r in rows}
    if len(out) != len(rows):
        raise ValueError("tags/dropped.json: one row per catalog (list a catalog's dropped problems in its members)")
    return out


@lru_cache(maxsize=1)
def problem_changes() -> list[dict[str, Any]]:
    """Every problem-level change of the formulas-as-written rebuild (tags/problem_changes.json): catalog, problem id,
    kind (removed, returned, truth-now-exists, rows-changed), reason and date."""
    with open(Path(__file__).resolve().parent / "tags" / "problem_changes.json", encoding="utf-8") as fh:
        return json.load(fh)["rows"]


def _dropped_row(catalog: str) -> dict[str, Any]:
    base = re.sub(r"-(share-alike|restricted)$", "", catalog)       # a set's parts go with the set
    return dropped().get(catalog) or dropped().get(base) or {}


def dropped_whole(catalog: str) -> bool:
    """Whether the rules leave out the whole catalog."""
    r = _dropped_row(catalog)
    return bool(r) and not r.get("members")


def dropped_members(catalog: str) -> set[str]:
    """The problems of a catalog the rules leave out (none when the catalog stays whole or goes whole)."""
    return set(_dropped_row(catalog).get("members") or [])


@lru_cache(maxsize=1)
def reference_laws() -> dict[tuple[str, str], dict[str, Any]]:
    """(catalog, problem id) -> why the problem's law does not reproduce its rows and how far it may miss them
    (tags/reference_laws.json: ``reason``, ``fvu_bound``). A data problem's formula is a 'reference' ground truth only
    with such a row (or the same two fields in its record): the builder refuses any other formula that misses."""
    with open(Path(__file__).resolve().parent / "tags" / "reference_laws.json", encoding="utf-8") as fh:
        return {(r["catalog"], str(i)): {"reason": r["reason"], "fvu_bound": float(r["fvu_bound"])}
                for r in json.load(fh) for i in r["ids"]}


@lru_cache(maxsize=1)
def citations() -> dict[str, dict[str, Any]]:
    """Each catalog's ``paper`` and ``data`` citation (tags/citations.json), where they exist."""
    with open(Path(__file__).resolve().parent / "tags" / "citations.json", encoding="utf-8") as fh:
        return {c["catalog"]: c for c in json.load(fh)}


def load_yaml(path: str | os.PathLike) -> Any:
    """A yaml file read with libyaml's safe loader where available (the same result, several times faster on the
    large catalogs)."""
    import yaml
    with open(path, encoding="utf-8") as fh:
        return yaml.load(fh, Loader=getattr(yaml, "CSafeLoader", yaml.SafeLoader))


def input_file(name: str | os.PathLike) -> Path:
    """The local copy of a file a record names: ``catalog-prep/raw/...`` under RAW, ``symbolic-data/...`` in this
    repository, anything else as given (the survey's working tree names its files by absolute path)."""
    text = str(name)
    if text.startswith("catalog-prep/raw/"):
        return RAW / text.removeprefix("catalog-prep/raw/")
    if text.startswith("symbolic-data/"):
        return REPO / text.removeprefix("symbolic-data/")
    return Path(text).expanduser()


@lru_cache(maxsize=1)
def testspecs() -> list[dict[str, Any]]:
    """The authors' test specifications, one record per problem with a test."""
    return _read("testspecs.json")["problems"]


def frozen_path(name: str) -> Path:
    """A frozen subsample's list (``frozen/<name>``)."""
    return PREP / "frozen" / name


def release_subsets() -> dict[str, Any]:
    return _read("release_subsets.json")


# text copied from the records into a catalog is public: no local paths, no internal wording
# (a path, not a web address: /home/ right after a host name, as in space.mit.edu/home/tegmark/, stays)
_PATH = r"(?<![\w.-])/home/[^/\s]+/"
_LOCAL = [(re.compile(_PATH + r"srbf_eval_local/workflow_archive/"), ""),
          (re.compile(_PATH + r"srbf_eval_local/"), ""),
          (re.compile(_PATH + r"Projects/symbolic-data(-wt-[\w-]+)?/"), "symbolic-data/"),
          (re.compile(_PATH), "~/"),
          # the survey's working copy: a file in its raw folder is named by its own path, its set records are
          # internal (no record ids in public text)
          (re.compile(r"(?<![\w/])(?:catalog-prep/)?raw/[\w.-]+/"), ""),
          (re.compile(r"(?<![\w/])(?:catalog-prep/)?sets/[\w.-]+?(?:\.\.[\w.-]+)?\.json"), "the benchmark survey record"),
          (re.compile(r"\bsets? (?:fresh|done|critic|interrupted)-\d+(?:(?:, | and )(?:fresh|done|critic|interrupted)-\d+)*"),
           "the benchmark survey records"),
          (re.compile(r"\bcatalog-prep (?:fresh|done|critic|interrupted)-\d+\b"), "the benchmark survey record"),
          (re.compile(r"\b(?:fresh|done|critic|interrupted)-\d+\b"), "a survey record"),
          # ruling numbers stay out of public text
          (re.compile(r";\s*(?:srbf |owner )?ruling \d{4}-\d\d-\d\d[^()]*(?:\([^()]*\)[^()]*)*\)"), ")"),
          (re.compile(r"\s*\((?:srbf |owner )?rulings?(?: [^()]*(?:\([^()]*\)[^()]*)*)?\)"), ""),
          (re.compile(r"\b(?:srbf|owner) ruling \d{4}-\d\d-\d\d(?:/\d\d)?(?: \(\w+\))?:?\s*"), ""),
          (re.compile(r"\bOWNER DECISION\b"), "DECISION"),
          (re.compile(r"\bowner call\b"), "srbf's call"),
          # the survey's notes name srbf's maintainer as "the owner"; a data owner and owner-occupied homes stay
          (re.compile(r"(?<![Dd]ata )\b(?:[Tt]he )?[Oo]wner\b(?!-occupied)"), "srbf")]


def public(value: Any) -> Any:
    """``value`` with every string's local paths and internal wording replaced (recursively through dicts and lists)."""
    if isinstance(value, str):
        for pattern, repl in _LOCAL:
            value = pattern.sub(repl, value)
        return value
    if isinstance(value, dict):
        return {k: public(v) for k, v in value.items()}
    if isinstance(value, list):
        return [public(v) for v in value]
    return value
