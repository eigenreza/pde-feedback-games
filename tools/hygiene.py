"""Checks on the files of the repository before they are shared.

Every file that is not ignored is read. Text is checked for dash characters used
as punctuation, for dates that describe the work rather than cited data, for
listed terms, for local paths, e-mail addresses and credentials. Images, PDFs
and videos are checked for timestamps in their metadata. Prose also gets style
warnings that a person reviews.

The listed terms are not stored here. `hygiene_terms.json` holds keyed hashes of
them, and the scanner hashes each word sequence of the text with the same secret
and compares. The secret is read from the environment variable TEXT_CHECK_KEY or
from the file named by TEXT_CHECK_KEY_FILE. Without it the term check cannot run
and the scan fails.

Usage:
    python -m tools.hygiene [--root DIR] [--warnings]
"""

from __future__ import annotations

import argparse
import fnmatch
import hashlib
import hmac
import io
import json
import os
import re
import struct
import sys
import tomllib
import unicodedata
import zlib
from dataclasses import dataclass, field
from pathlib import Path

HERE = Path(__file__).resolve().parent
TERMS_FILE = HERE / "hygiene_terms.json"
CONFIG_FILE = HERE / "hygiene_config.json"

EM_DASH = chr(0x2014)
EN_DASH = chr(0x2013)

PROSE_EXT = {".md", ".txt", ".rst", ".tex", ".html", ".htm"}
HASH_COMMENT_EXT = {".py", ".pyi", ".ps1", ".sh", ".toml", ".yml", ".yaml", ".cfg", ".ini"}
SLASH_COMMENT_EXT = {".ts", ".tsx", ".js", ".jsx", ".mjs", ".cjs", ".css", ".scss"}
CODE_EXT = HASH_COMMENT_EXT | SLASH_COMMENT_EXT
STYLE_EXT = {".css", ".scss", ".ts", ".tsx", ".js", ".jsx", ".html", ".svg"}
BINARY_EXT = {".png", ".jpg", ".jpeg", ".webp", ".gif", ".pdf", ".mp4", ".mov", ".m4v", ".webm", ".mkv"}
FONT_EXT = {".woff", ".woff2", ".ttf", ".otf"}

MONTHS = (
    "January|February|March|April|May|June|July|August|September|October|November|December"
    "|Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec"
)
DATE_PATTERNS = [
    re.compile(r"\b\d{4}-\d{2}-\d{2}\b"),
    re.compile(r"\b\d{4}/\d{2}/\d{2}\b"),
    re.compile(rf"\b(?:{MONTHS})\.?\s+(?:\d{{1,2}}(?:st|nd|rd|th)?\b|\d{{4}}\b)"),
    re.compile(rf"\b\d{{1,2}}(?:st|nd|rd|th)?\s+(?:of\s+)?(?:{MONTHS})\b"),
]
LOCAL_PATH = re.compile(r"(?:\b[A-Za-z]:[\\/](?![\\/])|/(?:home|Users|sessions)/)")
EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
SECRETS = [
    re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}"),
    re.compile(r"\bgithub_pat_[A-Za-z0-9_]{20,}"),
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    re.compile(r"\bAIza[0-9A-Za-z_-]{35}\b"),
    re.compile(r"\bxox[abprs]-[A-Za-z0-9-]{10,}"),
    re.compile(r"\bsk-[A-Za-z0-9]{20,}"),
    re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
    re.compile(r"(?i)\b(?:api[_-]?key|secret|token|password|passwd)\b\s*[:=]\s*['\"][A-Za-z0-9/+_.=-]{16,}['\"]"),
]
IPV4 = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")
EMOJI = re.compile(f"[{chr(0x1F000)}-{chr(0x1FAFF)}{chr(0x2600)}-{chr(0x27BF)}{chr(0xFE0F)}]")
WORD = re.compile(r"[^\W_]+")
CAMEL = re.compile(r"[A-Z]?[a-z]+|[A-Z]+(?![a-z])|\d+")
MD_REF_HEADING = re.compile(r"^(#{1,6})\s+(references|bibliography|sources)\b", re.IGNORECASE)
MD_HEADING = re.compile(r"^(#{1,6})\s+")
PDF_REF_HEADING = re.compile(r"^\s*(references|bibliography)\s*$", re.IGNORECASE)
# A page range in a reference entry: digits on both sides, the second page number may carry a letter
# (A629 to A652), and a range may be broken after the dash at the end of a line.
DIGIT_RANGE = re.compile(rf"\d{EN_DASH}(?=[A-Z]?\d|\s*$)")
SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"(\[])")

# Number of leading text lines of a PDF that count as its title block.
PDF_HEAD_LINES = 12


@dataclass
class Finding:
    level: str
    path: str
    line: int
    check: str
    detail: str = ""

    def format(self) -> str:
        where = f"{self.path}:{self.line}" if self.line else self.path
        tail = f" [{self.detail}]" if self.detail else ""
        return f"{self.level.upper():4} {where}: {self.check}{tail}"


@dataclass
class Config:
    skip_globs: list[str] = field(default_factory=list)
    data_globs: list[str] = field(default_factory=list)
    allowed_emails: list[str] = field(default_factory=list)
    restricted: dict[str, list[dict[str, str]]] = field(default_factory=dict)
    author_source: str = "pyproject.toml"


def load_config() -> Config:
    if CONFIG_FILE.is_file():
        return Config(**json.loads(CONFIG_FILE.read_text(encoding="utf-8")))
    return Config()


def fold(text: str) -> str:
    """Lower case without accents, so that a name matches in either spelling."""
    decomposed = unicodedata.normalize("NFKD", text)
    return "".join(c for c in decomposed if not unicodedata.combining(c)).casefold()


def tokenize(text: str) -> list[str]:
    """Folded words of a text. Every character that is not a letter or a digit separates words."""
    return [fold(m.group()) for m in WORD.finditer(text)]


def term_digest(secret: str, tokens: list[str]) -> str:
    message = " ".join(tokens).encode("utf-8")
    return hmac.new(secret.encode("utf-8"), message, hashlib.sha256).hexdigest()


def load_secret() -> str | None:
    value = os.environ.get("TEXT_CHECK_KEY")
    if value:
        return value.strip()
    name = os.environ.get("TEXT_CHECK_KEY_FILE")
    if name and Path(name).is_file():
        return Path(name).read_text(encoding="ascii").strip()
    return None


class TermMatcher:
    """Whole-word matches of hashed terms, which may span several words."""

    def __init__(self, secret: str, table: dict):
        self.secret = secret
        self.max_n = int(table.get("max_ngram", 1))
        self.group_of: dict[str, list[str]] = {}
        for group, digests in table.get("groups", {}).items():
            for digest in digests:
                self.group_of.setdefault(digest, []).append(group)
        self._seen: dict[tuple[str, ...], list[str]] = {}

    def _groups(self, tokens: tuple[str, ...]) -> list[str]:
        found = self._seen.get(tokens)
        if found is None:
            found = self.group_of.get(term_digest(self.secret, list(tokens)), [])
            self._seen[tokens] = found
        return found

    def scan(self, line: str) -> list[tuple[str, int, int]]:
        """(group, start, end) for every match in one line."""
        spans = [(m.start(), m.end(), fold(m.group())) for m in WORD.finditer(line)]
        hits = []
        for i in range(len(spans)):
            for n in range(1, min(self.max_n, len(spans) - i) + 1):
                window = spans[i : i + n]
                for group in self._groups(tuple(s[2] for s in window)):
                    hits.append((group, window[0][0], window[-1][1]))
            word = line[spans[i][0] : spans[i][1]]
            parts = CAMEL.findall(word)
            if len(parts) > 1:
                for part in parts:
                    for group in self._groups((fold(part),)):
                        hits.append((group, spans[i][0], spans[i][1]))
        return hits


def glob_match(rel: str, patterns: list[str]) -> bool:
    for pattern in patterns:
        if fnmatch.fnmatch(rel, pattern):
            return True
        if pattern.endswith("/**") and (rel + "/").startswith(pattern[:-2]):
            return True
    return False


def _ignore_patterns(root: Path) -> list[str]:
    sources = [root / ".gitignore"]
    base = os.environ.get("XDG_CONFIG_HOME")
    sources.append((Path(base) if base else Path.home() / ".config") / "git" / "ignore")
    patterns = []
    for source in sources:
        if source.is_file():
            for raw in source.read_text(encoding="utf-8", errors="replace").splitlines():
                raw = raw.strip()
                if raw and not raw.startswith(("#", "!")):
                    patterns.append(raw)
    return patterns


def _ignored(rel: str, is_dir: bool, patterns: list[str]) -> bool:
    """A small reading of the ignore rules: enough for plain names, globs and folder patterns."""
    parts = rel.split("/")
    for pattern in patterns:
        dir_only = pattern.endswith("/")
        body = pattern.strip("/")
        anchored = pattern.startswith("/") or "/" in body
        if body.startswith("**/"):
            body, anchored = body[3:], False
        if anchored:
            names = ["/".join(parts[: i + 1]) for i in range(len(parts))]
        else:
            names = parts
        for i, name in enumerate(names):
            last = i == len(names) - 1
            if dir_only and last and not is_dir:
                continue
            if fnmatch.fnmatch(name, body):
                return True
    return False


def list_files(root: Path) -> list[Path]:
    """Every file under root that the ignore rules do not exclude."""
    patterns = _ignore_patterns(root)
    files = []
    for folder, dirnames, filenames in os.walk(root):
        rel_dir = Path(folder).relative_to(root).as_posix()
        rel_dir = "" if rel_dir == "." else rel_dir + "/"
        dirnames[:] = sorted(d for d in dirnames if d != ".git" and not _ignored(rel_dir + d, True, patterns))
        for name in sorted(filenames):
            if not _ignored(rel_dir + name, False, patterns):
                files.append(root / (rel_dir + name))
    return files


def _comment_part(line: str, ext: str) -> str:
    """The comment on a line of code, by a simple rule that does not parse strings."""
    if ext in HASH_COMMENT_EXT:
        at = line.find("#")
        return line[at:] if at >= 0 else ""
    if line.lstrip().startswith(("/*", "*")):
        return line
    at = line.find("//")
    while at > 0 and line[at - 1] == ":":
        at = line.find("//", at + 2)
    return line[at:] if at >= 0 else ""


def _reference_lines(lines: list[str], kind: str) -> set[int]:
    """Indices of the lines that belong to a reference list."""
    inside: set[int] = set()
    if kind == "all":
        return set(range(len(lines)))
    if kind == "pdf":
        for i, line in enumerate(lines):
            if PDF_REF_HEADING.match(line):
                return set(range(i, len(lines)))
        return inside
    level = 0
    for i, line in enumerate(lines):
        start = MD_REF_HEADING.match(line)
        if start:
            level = len(start.group(1))
            continue
        heading = MD_HEADING.match(line)
        if heading and level and len(heading.group(1)) <= level:
            level = 0
        if level:
            inside.add(i)
    return inside


def _restricted_ok(rel: str, i: int, line: str, in_refs: bool, places: list[dict[str, str]]) -> bool:
    for place in places:
        if not glob_match(rel, [place["glob"]]):
            continue
        region = place.get("region", "any")
        if region == "head" and i >= PDF_HEAD_LINES:
            continue
        if region == "references" and not in_refs:
            continue
        if "line" in place and not re.search(place["line"], line):
            continue
        return True
    return False


def check_text(
    rel: str,
    text: str,
    matcher: TermMatcher | None,
    cfg: Config,
    exceptions: list[dict[str, str]],
    findings: list[Finding],
    from_pdf: bool = False,
) -> None:
    path = Path(rel)
    ext = ".pdf" if from_pdf else path.suffix.lower()
    is_prose = from_pdf or ext in PROSE_EXT or path.name in {"LICENSE", "README"}
    is_data = glob_match(rel, cfg.data_globs)
    lines = text.splitlines()
    if from_pdf:
        refs = _reference_lines(lines, "pdf")
    elif ext == ".bib":
        refs = _reference_lines(lines, "all")
    elif is_prose:
        refs = _reference_lines(lines, "md")
    else:
        refs = set()
    in_fence = False

    def add(level: str, i: int, check: str, detail: str = "") -> None:
        findings.append(Finding(level, rel, i + 1, check, detail))

    for i, line in enumerate(lines):
        if line.lstrip().startswith("```"):
            in_fence = not in_fence
        if EM_DASH in line:
            add("fail", i, "em dash")
        if EN_DASH in line:
            rest = DIGIT_RANGE.sub("", line) if i in refs else line
            if EN_DASH in rest:
                add("fail", i, "en dash outside a number range in a reference entry")
        if EMOJI.search(line):
            add("fail", i, "emoji")
        if LOCAL_PATH.search(line):
            add("fail", i, "local path")
        for m in EMAIL.finditer(line):
            if m.group() not in cfg.allowed_emails:
                add("fail", i, "e-mail address", m.group())
        if any(p.search(line) for p in SECRETS):
            add("fail", i, "credential-like string")
        for m in IPV4.finditer(line):
            if all(int(x) <= 255 for x in m.group().split(".")):
                add("warn", i, "IPv4 address or dotted version", m.group())

        # Dates: whole line in prose and settings files, comments only in code.
        comment = _comment_part(line, ext) if ext in CODE_EXT and ext not in {".toml", ".yml", ".yaml", ".cfg", ".ini"} else line
        dated_scope = "" if (i in refs or is_data) else comment
        # A recorded exception covers a date that belongs to a quoted text, such as the version line of a license.
        quoted = any(glob_match(rel, [e["file"]]) and fold(e["phrase"]) in fold(line) for e in exceptions)
        for pattern in DATE_PATTERNS:
            m = pattern.search(dated_scope)
            if m and not quoted:
                add("fail", i, "date describing the work", m.group())
                break

        if matcher is None:
            continue
        for group, start, end in matcher.scan(line):
            found = line[start:end]
            if group == "fail":
                add("fail", i, "listed term", found)
            elif group == "fail_except_style":
                after = line[end:].lstrip()
                if not (ext in STYLE_EXT and after.startswith((":", "="))):
                    add("fail", i, "listed term", found)
            elif group == "references_only":
                if i not in refs:
                    add("fail", i, "name outside a reference list", found)
            elif group == "dated":
                if dated_scope and start >= len(line) - len(dated_scope):
                    add("fail", i, "wording that dates the work", found)
            elif group == "needs_exception":
                if not any(
                    glob_match(rel, [e["file"]]) and fold(e["phrase"]) in fold(line) for e in exceptions
                ):
                    add("fail", i, "listed word without a recorded technical use", found)
            elif group == "warn":
                if is_prose or (ext in CODE_EXT and start >= len(line) - len(_comment_part(line, ext))):
                    add("warn", i, "style word", found)
            elif group.startswith("restricted:"):
                places = cfg.restricted.get(group.split(":", 1)[1], [])
                if not _restricted_ok(rel, i, line, i in refs, places):
                    add("fail", i, "name outside its allowed places", found)

    if is_prose and ext in {".md", ".pdf"}:
        _shape_warnings(rel, lines, refs, findings)


def _shape_warnings(rel: str, lines: list[str], refs: set[int], findings: list[Finding]) -> None:
    paragraphs: list[tuple[int, list[str]]] = []
    current: list[str] = []
    start = 0
    in_fence = False
    for i, line in enumerate(lines + [""]):
        s = line.strip()
        if s.startswith("```"):
            in_fence = not in_fence
            s = ""
        skip = in_fence or i in refs or s.startswith(("#", "|", ">", "<!--", "![", "[")) or re.match(r"^([-*+]|\d+\.)\s", s)
        if not s or skip:
            if current:
                paragraphs.append((start, current))
            current = []
            continue
        if not current:
            start = i
        current.append(s)
    for start, paragraph in paragraphs:
        sentences = [x for x in SENTENCE_END.split(" ".join(paragraph)) if x.strip()]
        for sentence in sentences:
            words = len(sentence.split())
            if words > 35:
                findings.append(Finding("warn", rel, start + 1, "sentence over 35 words", str(words)))
        if len(sentences) > 8:
            findings.append(Finding("warn", rel, start + 1, "paragraph over 8 sentences", str(len(sentences))))
    bullets = [ln.strip() for ln in lines if re.match(r"^\s*[-*+]\s", ln)]
    if len(bullets) >= 3 and all(re.match(r"^[-*+]\s+\*\*", b) for b in bullets):
        findings.append(Finding("warn", rel, 1, "every bullet starts with a bold label"))


def _png_chunks(data: bytes):
    at = 8
    while at + 8 <= len(data):
        length, kind = struct.unpack(">I4s", data[at : at + 8])
        yield kind.decode("latin-1")
        at += 12 + length


def _expected_author(root: Path, cfg: Config) -> str | None:
    source = root / cfg.author_source
    if not source.is_file():
        return None
    authors = tomllib.loads(source.read_text(encoding="utf-8")).get("project", {}).get("authors", [])
    return authors[0].get("name") if authors else None


def check_binary(rel: str, data: bytes, author: str | None, findings: list[Finding]) -> str | None:
    """Metadata checks. Returns the text of a PDF, or None for other files."""
    ext = Path(rel).suffix.lower()

    def fail(check: str, detail: str = "") -> None:
        findings.append(Finding("fail", rel, 0, check, detail))

    if ext == ".png":
        for kind in _png_chunks(data):
            if kind in {"tIME", "tEXt", "iTXt", "zTXt", "eXIf"}:
                fail(f"PNG metadata chunk {kind}")
    elif ext in {".jpg", ".jpeg"}:
        if b"Exif\x00\x00" in data[:65536] or b"http://ns.adobe.com/xap/" in data[:65536]:
            fail("JPEG EXIF or XMP metadata")
    elif ext == ".webp":
        if b"EXIF" in data[12:4096] or b"XMP " in data:
            fail("WebP EXIF or XMP metadata")
    elif ext == ".gif":
        if b"\x21\xfe" in data or b"XMP DataXMP" in data:
            fail("GIF comment or XMP metadata")
    elif ext in {".mp4", ".mov", ".m4v"}:
        at = data.find(b"mvhd")
        if at >= 0:
            if data[at + 4] == 1:
                created, modified = struct.unpack(">QQ", data[at + 8 : at + 24])
            else:
                created, modified = struct.unpack(">II", data[at + 8 : at + 16])
            if created or modified:
                fail("video creation or modification time")
    elif ext in {".webm", ".mkv"}:
        if b"\x44\x61\x88" in data[:65536]:
            fail("Matroska DateUTC element")
    elif ext == ".pdf":
        for marker in (b"/CreationDate", b"/ModDate", b"xmp:CreateDate", b"xmp:ModifyDate", b"xmp:MetadataDate"):
            if marker in data:
                fail(f"PDF timestamp {marker.decode()}")
        for m in re.finditer(rb"stream\r?\n", data):
            end = data.find(b"endstream", m.end())
            try:
                raw = zlib.decompress(data[m.end() : end]) if end > 0 else b""
            except zlib.error:
                continue
            if b"xmp:CreateDate" in raw or b"xmp:ModifyDate" in raw or b"/CreationDate" in raw:
                fail("PDF timestamp inside a compressed stream")
                break
        try:
            from pypdf import PdfReader
        except ImportError:
            findings.append(Finding("fail", rel, 0, "PDF text and metadata not checked (pypdf is missing)"))
            return None
        reader = PdfReader(io.BytesIO(data))
        info = reader.metadata or {}
        if author is not None and info.get("/Author") != author:
            fail("PDF author field differs from the package author", str(info.get("/Author")))
        for field_name in ("/Creator", "/Producer"):
            value = str(info.get(field_name, ""))
            if value and not re.search(r"(?i)tex", value):
                fail(f"PDF {field_name[1:]} field names something other than TeX", value)
        return "\n".join(page.extract_text() or "" for page in reader.pages)
    return None


def run_checks(root: Path, secret: str | None = None, exceptions: list[dict[str, str]] | None = None) -> list[Finding]:
    """Scan the tree under root and return every finding."""
    root = root.resolve()
    cfg = load_config()
    secret = secret or load_secret()
    matcher = None
    if secret and TERMS_FILE.is_file():
        matcher = TermMatcher(secret, json.loads(TERMS_FILE.read_text(encoding="utf-8")))
    exceptions = exceptions or []
    author = _expected_author(root, cfg)
    findings: list[Finding] = []
    if matcher is None:
        findings.append(Finding("fail", "-", 0, "term check skipped: no secret or no term table"))
    for path in list_files(root):
        rel = path.relative_to(root).as_posix()
        if glob_match(rel, cfg.skip_globs):
            continue
        if matcher is not None:
            for group, start, end in matcher.scan(rel):
                if group in {"fail", "references_only", "needs_exception", "fail_except_style"} or group.startswith("restricted:"):
                    findings.append(Finding("fail", rel, 0, "listed term in a file name", rel[start:end]))
        data = path.read_bytes()
        ext = path.suffix.lower()
        if ext in BINARY_EXT:
            text = check_binary(rel, data, author, findings)
            if text is not None:
                check_text(rel, text, matcher, cfg, exceptions, findings, from_pdf=True)
            continue
        if ext in FONT_EXT:
            continue
        try:
            text = data.decode("utf-8")
        except UnicodeDecodeError:
            if not glob_match(rel, cfg.data_globs):
                findings.append(Finding("warn", rel, 0, "binary file not checked"))
            continue
        check_text(rel, text, matcher, cfg, exceptions, findings)
    return findings


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", type=Path, default=HERE.parent)
    parser.add_argument("--warnings", action="store_true", help="list warnings as well as failures")
    args = parser.parse_args(argv)
    findings = run_checks(args.root)
    failures = [f for f in findings if f.level == "fail"]
    warnings = [f for f in findings if f.level == "warn"]
    for finding in failures + (warnings if args.warnings else []):
        print(finding.format())
    print(f"hygiene: {len(failures)} failure(s), {len(warnings)} warning(s)")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
