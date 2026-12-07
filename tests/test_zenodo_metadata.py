""".zenodo.json (read by Zenodo when a GitHub release is archived) must be valid JSON
and say the same as CITATION.cff, so the DOI record and the citation file can't drift.

CITATION.cff is read with a few regular expressions instead of a YAML parser, to keep
PyYAML out of the dev dependencies; the file is flat enough for that.
"""
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ZENODO = json.loads((ROOT / ".zenodo.json").read_text(encoding="utf-8"))
CFF = (ROOT / "CITATION.cff").read_text(encoding="utf-8")


def cff_scalar(key):
    m = re.search(rf'^{key}:\s*"?(.*?)"?\s*$', CFF, flags=re.M)
    assert m, f"{key} not found in CITATION.cff"
    return m.group(1)


def cff_block(key):
    """The indented lines under a top-level `key:`."""
    m = re.search(rf"^{key}:.*\n((?:[ \t]+.*\n?)+)", CFF, flags=re.M)
    assert m, f"{key} not found in CITATION.cff"
    return m.group(1)


def test_title_matches_citation_file():
    assert ZENODO["title"] == cff_scalar("title")


def test_creators_match_citation_file():
    authors = cff_block("authors")
    given = re.findall(r"given-names:\s*(.+)", authors)
    family = re.findall(r"family-names:\s*(.+)", authors)
    assert given and len(given) == len(family)
    expected = [f"{f.strip()}, {g.strip()}" for g, f in zip(given, family)]
    assert [c["name"] for c in ZENODO["creators"]] == expected
    # ORCIDs only if the citation file has them; nothing else about a person goes in
    orcids = re.findall(r"orcid:\s*\"?(?:https://orcid.org/)?([\dX-]+)", authors)
    assert [c["orcid"] for c in ZENODO["creators"] if "orcid" in c] == orcids
    assert all(set(c) <= {"name", "orcid"} for c in ZENODO["creators"])


def test_description_is_the_citation_abstract():
    abstract = " ".join(line.strip() for line in cff_block("abstract").splitlines())
    assert ZENODO["description"] == abstract


def test_type_license_and_keywords():
    assert ZENODO["upload_type"] == "software" == cff_scalar("type")
    assert ZENODO["license"] == cff_scalar("license")
    assert (ROOT / "LICENSE").read_text(encoding="utf-8").startswith(f"{ZENODO['license']} License")
    assert ZENODO["keywords"] == re.findall(r"-\s*(.+)", cff_block("keywords"))


def test_version_matches_citation_file_and_package():
    pyproject = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    package = re.search(r'^version\s*=\s*"(.+)"', pyproject, flags=re.M).group(1)
    assert ZENODO["version"] == cff_scalar("version") == package


def test_related_identifiers_only_for_papers_the_citation_file_references():
    if not re.search(r"^(references|preferred-citation):", CFF, flags=re.M):
        assert "related_identifiers" not in ZENODO
        return
    cited = re.findall(r'^\s+doi:\s*"?(.+?)"?\s*$', cff_block("references"), flags=re.M)
    related = ZENODO["related_identifiers"]
    assert [r["identifier"] for r in related] == cited
    assert all(r["scheme"] == "doi" and r["relation"] == "references" for r in related)
