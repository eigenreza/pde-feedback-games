"""The scanner is tested on a made-up term table, so that no real term appears here."""

from __future__ import annotations

from tools import hygiene

SECRET = "test-secret"

# Strings that the scanner itself would flag are put together from parts.
DAY = "-".join(["2020", "01", "02"])
MONTH = " ".join(["March", "2020"])
ADDRESS = "@".join(["someone", "example.org"])
DRIVE = "C:" + "\\data\\x"
UNIX_HOME = "/" + "home/someone/x"


def make_matcher(**groups: list[str]) -> hygiene.TermMatcher:
    table = {"max_ngram": 1, "groups": {}}
    for name, terms in groups.items():
        digests = []
        for term in terms:
            tokens = hygiene.tokenize(term)
            table["max_ngram"] = max(table["max_ngram"], len(tokens))
            digests.append(hygiene.term_digest(SECRET, tokens))
        table["groups"][name.replace("__", ":")] = digests
    return hygiene.TermMatcher(SECRET, table)


def scan(rel: str, text: str, matcher=None, exceptions=None, cfg=None, from_pdf=False):
    findings: list[hygiene.Finding] = []
    hygiene.check_text(rel, text, matcher, cfg or hygiene.Config(), exceptions or [], findings, from_pdf=from_pdf)
    return findings


def checks(findings, level="fail"):
    return [f.check for f in findings if f.level == level]


def test_dashes_fail_and_number_ranges_in_references_pass():
    assert "em dash" in checks(scan("a.md", "one \u2014 two"))
    assert checks(scan("a.md", "pages 3\u20135")) == ["en dash outside a number range in a reference entry"]
    assert checks(scan("a.md", "## References\n\n1. A paper, 3\u20135.")) == []


def test_dates_fail_in_prose_and_in_comments_only_for_code():
    assert checks(scan("a.md", f"Done on {DAY}.")) == ["date describing the work"]
    assert checks(scan("a.md", f"Finished in {MONTH}.")) == ["date describing the work"]
    assert checks(scan("a.py", f"x = '{DAY}'")) == []
    assert checks(scan("a.py", f"x = 1  # {DAY}")) == ["date describing the work"]
    assert checks(scan("a.md", f"## References\n\n1. A paper. {MONTH}.")) == []


def test_a_date_in_a_quoted_text_passes_with_a_recorded_exception_only():
    line = "FONT LICENSE Version 1.1 - 26 February 2007"
    allowed = [{"file": "site/public/OFL.txt", "phrase": "Version 1.1 - 26 February 2007", "why": "version line of a license text"}]
    assert checks(scan("site/public/OFL.txt", line)) != []
    assert checks(scan("site/public/OFL.txt", line, exceptions=allowed)) == []
    assert checks(scan("docs/a.md", line, exceptions=allowed)) != []
    assert checks(scan("site/public/OFL.txt", "written on 26 February 2007", exceptions=allowed)) != []


def test_paths_addresses_and_secrets_fail():
    assert "local path" in checks(scan("a.md", f"see {DRIVE}"))
    assert "local path" in checks(scan("a.md", f"see {UNIX_HOME}"))
    assert "e-mail address" in checks(scan("a.md", f"write to {ADDRESS}"))
    cfg = hygiene.Config(allowed_emails=[ADDRESS])
    assert checks(scan("a.md", f"write to {ADDRESS}", cfg=cfg)) == []


def test_hashed_terms_match_whole_words_in_any_case_and_across_separators():
    matcher = make_matcher(fail=["zebra", "blue whale"])
    assert checks(scan("a.md", "A Zebra here.", matcher)) == ["listed term"]
    assert checks(scan("a.md", "Zebras here.", matcher)) == []
    assert checks(scan("a.py", "blue_whale = 1", matcher)) == ["listed term"]
    assert checks(scan("a.py", "theZebraCount = 1", matcher)) == ["listed term"]
    assert checks(scan("a.md", "a blue-whale", matcher)) == ["listed term"]


def test_accents_do_not_hide_a_term():
    matcher = make_matcher(fail=["zebra"])
    assert checks(scan("a.md", "A z\u00e9bra here.", matcher)) == ["listed term"]


def test_names_allowed_in_reference_lists_only():
    matcher = make_matcher(references_only=["okapi"])
    assert checks(scan("a.md", "As Okapi showed.", matcher)) == ["name outside a reference list"]
    assert checks(scan("a.md", "## References\n\n1. Okapi, A paper.", matcher)) == []
    assert checks(scan("p.pdf", "Text.\nReferences\n[1] Okapi, A paper.", matcher, from_pdf=True)) == []


def test_words_that_need_a_recorded_exception():
    matcher = make_matcher(needs_exception=["quokka"])
    assert checks(scan("docs/a.md", "the quokka of the lemma", matcher)) == ["listed word without a recorded technical use"]
    allowed = [{"file": "docs/a.md", "phrase": "quokka of the lemma", "reason": "technical"}]
    assert checks(scan("docs/a.md", "the quokka of the lemma", matcher, exceptions=allowed)) == []
    assert checks(scan("docs/b.md", "the quokka of the lemma", matcher, exceptions=allowed)) != []


def test_restricted_name_passes_only_at_its_places():
    matcher = make_matcher(restricted__author=["ocelot"])
    cfg = hygiene.Config(restricted={"author": [{"glob": "LICENSE", "line": "Copyright"}]})
    assert checks(scan("LICENSE", "Copyright (c) A. Ocelot", matcher, cfg=cfg)) == []
    assert checks(scan("LICENSE", "Thanks to A. Ocelot", matcher, cfg=cfg)) == ["name outside its allowed places"]
    assert checks(scan("README.md", "Copyright (c) A. Ocelot", matcher, cfg=cfg)) == ["name outside its allowed places"]


def test_style_property_exception():
    matcher = make_matcher(fail_except_style=["ibis"])
    assert checks(scan("a.css", "  ibis: none;", matcher)) == []
    assert checks(scan("a.ts", "el.style.ibis = 'none'", matcher)) == []
    assert checks(scan("a.ts", "const ibis = 1 + other", matcher)) == []
    assert checks(scan("a.ts", "move(ibis)", matcher)) == ["listed term"]
    assert checks(scan("a.md", "the ibis: a bird", matcher)) == ["listed term"]


def test_dating_words_and_style_words():
    matcher = make_matcher(dated=["refreshed"], warn=["shiny"])
    assert checks(scan("a.md", "Refreshed weekly.", matcher)) == ["wording that dates the work"]
    assert checks(scan("a.py", "refreshed = 1", matcher)) == []
    assert checks(scan("a.py", "x = 1  # refreshed", matcher)) == ["wording that dates the work"]
    assert checks(scan("a.md", "A shiny result.", matcher), "warn") == ["style word"]
    assert checks(scan("a.py", "shiny = 1", matcher), "warn") == []


def test_long_sentences_and_paragraphs_warn():
    long_sentence = " ".join(["word"] * 36) + "."
    assert "sentence over 35 words" in checks(scan("a.md", long_sentence), "warn")
    paragraph = " ".join(["Short one."] * 9)
    assert "paragraph over 8 sentences" in checks(scan("a.md", paragraph), "warn")


def test_png_metadata_chunks_fail():
    import struct
    import zlib

    def chunk(kind: bytes, body: bytes) -> bytes:
        return struct.pack(">I", len(body)) + kind + body + struct.pack(">I", zlib.crc32(kind + body))

    header = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", b"\x00" * 13)
    findings: list[hygiene.Finding] = []
    hygiene.check_binary("a.png", header + chunk(b"tIME", b"\x00" * 7) + chunk(b"IEND", b""), None, findings)
    assert [f.check for f in findings] == ["PNG metadata chunk tIME"]
    findings = []
    hygiene.check_binary("a.png", header + chunk(b"IEND", b""), None, findings)
    assert findings == []


def test_ignore_rules_and_file_listing(tmp_path):
    (tmp_path / ".gitignore").write_text("private/\n*.log\npaper/*/\n", encoding="utf-8")
    for rel in ["a.md", "private/x.md", "run.log", "paper/one.pdf", "paper/src/main.tex", "src/b.py"]:
        target = tmp_path / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("x", encoding="utf-8")
    listed = {p.relative_to(tmp_path).as_posix() for p in hygiene.list_files(tmp_path)}
    assert listed == {".gitignore", "a.md", "paper/one.pdf", "src/b.py"}
