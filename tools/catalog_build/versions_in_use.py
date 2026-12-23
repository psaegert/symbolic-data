"""Bring ``tags/versions_in_use.json`` up to date: per catalog the latest version that is published and the latest that a
render of frozen draws read. Run it after every upload and after every render:

    python tools/catalog_build/versions_in_use.py --published manifest.json [...] --rendered draws/<release>/manifest.json [...]

With ``--check`` it writes nothing and stops where the table is behind the manifests. ``--published`` takes the
``manifest.json`` of the asset repositories on Hugging Face, ``--rendered`` the one of a render. A version in the table
never goes down. The builders refuse to write changed problems under a version that is in use
(``check_version`` in ``build_formula_catalogs.py``), so an outdated table lets them reuse a version number.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Iterable

TABLE = Path(__file__).resolve().parent / "tags" / "versions_in_use.json"


def published_versions(manifest: dict[str, Any]) -> dict[str, int]:
    """catalog -> its latest version in an asset repository's manifest."""
    return {name: max(int(v) for v in entry["versions"]) for name, entry in manifest.items()
            if isinstance(entry, dict) and entry.get("versions")}


def rendered_versions(manifest: dict[str, Any]) -> dict[str, int]:
    """catalog -> the version a render of frozen draws read."""
    return {name: int(entry["version"]) for name, entry in manifest["catalogs"].items() if entry.get("version") is not None}


def updated(table: dict[str, dict[str, int | None]], published: Iterable[dict[str, int]],
            rendered: Iterable[dict[str, int]]) -> dict[str, dict[str, int | None]]:
    """The table with every version of ``published`` and ``rendered`` that is above its own."""
    out = {name: dict(row) for name, row in table.items()}
    for key, sources in (("published", published), ("rendered", rendered)):
        for versions in sources:
            for name, version in versions.items():
                row = out.setdefault(name, {"published": None, "rendered": None})
                row[key] = max(version, row[key] or 0)
    return dict(sorted(out.items()))


def behind(table: dict[str, dict[str, int | None]], new: dict[str, dict[str, int | None]]) -> list[str]:
    """What the manifests have that the table lacks, one line per catalog and column."""
    return [f"{name}: {key} {row[key]}, the table says {(table.get(name) or {}).get(key)}" for name, row in new.items()
            for key in ("published", "rendered") if row[key] != (table.get(name) or {}).get(key)]


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--published", nargs="*", default=[], type=Path)
    ap.add_argument("--rendered", nargs="*", default=[], type=Path)
    ap.add_argument("--check", action="store_true", help="write nothing; stop where the table is behind the manifests")
    a = ap.parse_args(argv)
    doc = json.loads(TABLE.read_text(encoding="utf-8"))
    new = updated(doc["catalogs"], [published_versions(json.loads(p.read_text(encoding="utf-8"))) for p in a.published],
                  [rendered_versions(json.loads(p.read_text(encoding="utf-8"))) for p in a.rendered])
    late = behind(doc["catalogs"], new)
    if a.check:
        if late:
            raise SystemExit("\n".join([f"{TABLE.name} is behind the manifests in {len(late)} places:", *late]))
        print(f"{TABLE.name} is up to date")
        return
    TABLE.write_text(json.dumps({**doc, "catalogs": new}, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"{len(late)} entries of {len({line.split(':')[0] for line in late})} catalogs updated, {len(new)} catalogs in the table")


if __name__ == "__main__":
    main()
