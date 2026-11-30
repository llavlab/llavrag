"""Documents -> passages. PDF, DOCX, Markdown, plain text and HTML become Markdown-like text (headings kept as `#`
lines). Each heading-scoped section is split into passages of at most ~1,200 characters at sentence ends (the retrieval
core's sentence splitter, llavrag.core.chunk.split_text). Each passage becomes one corpus row: the unit that the lexical
index, the dense index and the judge rank (the benchmark corpora use paragraph-sized rows too).

Experimental (``llavrag index --code``): source-code files are indexed as plain text. They are cut at blank lines into
chunks of at most ~1,200 characters, and each chunk's text is the file's relative path, a newline, then the chunk.

Limits: every reader refuses a file larger than the size cap (default 256 MB; ``--max-file-mb`` or
LLAVRAG_MAX_FILE_MB). A DOCX's word/document.xml is read only when its declared size is at most 64 MB and its
compression ratio is plausible, is streamed with a byte count, must be UTF-8 or UTF-16, and must not declare a DTD or
entities. Symbolic links
that resolve outside the indexed folder are skipped unless ``follow_symlinks`` is set."""
from __future__ import annotations

import hashlib
import os
import re
import zipfile
from html.parser import HTMLParser
from pathlib import Path
from xml.etree import ElementTree

SUFFIXES = {".pdf": "pdf", ".docx": "docx", ".md": "md", ".markdown": "md", ".txt": "txt", ".text": "txt",
            ".rst": "txt", ".html": "html", ".htm": "html", ".jsonl": "jsonl"}
CODE_SUFFIXES = {".py", ".js", ".ts", ".go", ".rs", ".java", ".c", ".cpp", ".h", ".rb", ".php", ".md"}
DEFAULT_PASSAGE_CHARS = 1200
SKIP_DIRS = {"node_modules", "__pycache__", "venv", "build", "dist", "target"}  # code mode only (hidden folders are always skipped)
DEFAULT_MAX_FILE_MB = 256          # per input file, every reader (--max-file-mb, LLAVRAG_MAX_FILE_MB)
DOCX_XML_MAX_BYTES = 64 * 2**20    # word/document.xml, uncompressed
DOCX_MAX_RATIO = 100               # uncompressed / compressed size of word/document.xml (checked above 1 MB)
MAX_TITLE_CHARS = 300              # passage titles and heading paths (Markdown/DOCX/HTML headings, HTML <title>, JSONL)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


# ------------------------------------------------------------------------------------------ limits


def max_file_bytes(max_mb: float | None = None) -> int:
    """The per-file size cap in bytes: max_mb, else $LLAVRAG_MAX_FILE_MB, else 256 MB."""
    if max_mb is None:
        env = os.environ.get("LLAVRAG_MAX_FILE_MB", "").strip()
        max_mb = float(env) if env else DEFAULT_MAX_FILE_MB
    if float(max_mb) <= 0:
        raise ValueError(f"the file size cap must be positive, got {max_mb} MB")
    return int(float(max_mb) * 2**20)


def _limit(max_bytes: int | None) -> int:
    return max_bytes if max_bytes is not None else max_file_bytes()


def _too_large(path: Path, size: int, limit: int) -> ValueError:
    return ValueError(f"{path.name} is larger than the {limit / 2**20:g} MB size cap ({size / 2**20:.1f} MB); raise it "
                      "with --max-file-mb or LLAVRAG_MAX_FILE_MB")


def _check_size(path: Path, max_bytes: int | None) -> None:
    limit, size = _limit(max_bytes), path.stat().st_size
    if size > limit:
        raise _too_large(path, size, limit)


def read_bytes(path: Path, max_bytes: int | None = None) -> bytes:
    """The file's bytes, refusing more than the size cap (read with a bound, so a growing file cannot exceed it)."""
    limit = _limit(max_bytes)
    with path.open("rb") as f:
        raw = f.read(limit + 1)
    if len(raw) > limit:
        raise _too_large(path, max(len(raw), path.stat().st_size), limit)
    return raw


# ------------------------------------------------------------------------------------------ readers


def read_text(path: Path, max_bytes: int | None = None) -> str:
    raw = read_bytes(path, max_bytes)
    for enc in ("utf-8", "utf-16"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("latin-1")


def read_pdf(path: Path, max_bytes: int | None = None) -> tuple[str, list[tuple[int, int]]]:
    """Text of every page joined by blank lines + [(char offset, page number)]."""
    import io
    from pypdf import PdfReader
    reader = PdfReader(io.BytesIO(read_bytes(path, max_bytes)))
    parts, pages, offset = [], [], 0
    for number, page in enumerate(reader.pages, 1):
        try:
            text = page.extract_text() or ""
        except Exception:  # damaged page: keep going
            text = ""
        text = re.sub(r"[ \t]+\n", "\n", text).strip()
        if not text:
            continue
        pages.append((offset, number))
        parts.append(text)
        offset += len(text) + 2
    return "\n\n".join(parts), pages


W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"


_XML_DECL_ENCODING = re.compile(rb'^(?:\xef\xbb\xbf)?\s*<\?xml[^>]*?\bencoding\s*=\s*["\']([A-Za-z0-9._-]+)["\']')


def _xml_encoding(head: bytes, name: str) -> str:
    """UTF-8 or UTF-16 (the encodings Office XML allows), from the byte-order mark, the first bytes or the XML
    declaration; any other declared encoding is refused, so the DTD check below always sees the real bytes."""
    if head.startswith(b"\xff\xfe") or head.startswith(b"<\x00"):
        return "utf-16-le"
    if head.startswith(b"\xfe\xff") or head.startswith(b"\x00<"):
        return "utf-16-be"
    if head.startswith((b"\x00\x00", b"\x4c\x6f\xa7\x94")):   # UTF-32 / EBCDIC
        raise ValueError(f"{name} is not UTF-8 or UTF-16")
    m = _XML_DECL_ENCODING.match(head)
    if m and m.group(1).lower().replace(b"_", b"-") not in (b"utf-8", b"utf8"):
        raise ValueError(f"{name} declares the encoding {m.group(1).decode('ascii', 'replace')}; only UTF-8 and UTF-16 "
                         "are read")
    return "utf-8"


def _dtd_pattern(encoding: str) -> re.Pattern:
    words = ("<!DOCTYPE", "<!ENTITY")
    return re.compile(b"|".join(re.escape(w.encode(encoding)) for w in words))


def _docx_xml_chunks(z: zipfile.ZipFile, name: str = "word/document.xml"):
    """Stream one XML member of a DOCX: refuse it before reading when its declared size is over 64 MB or its
    compression ratio is implausible (a zip bomb), stop when more bytes arrive than declared or allowed, accept only
    UTF-8 and UTF-16 text, and refuse any DTD or entity declaration (Office XML has none)."""
    info = z.getinfo(name)
    if info.file_size > DOCX_XML_MAX_BYTES:
        raise ValueError(f"{name} would unpack to {info.file_size / 2**20:.0f} MB (limit {DOCX_XML_MAX_BYTES // 2**20} MB)")
    if info.file_size > 2**20 and info.file_size > DOCX_MAX_RATIO * max(info.compress_size, 1):
        raise ValueError(f"{name} has a compression ratio above {DOCX_MAX_RATIO}:1 (possible zip bomb)")
    limit, total, tail, dtd = min(info.file_size, DOCX_XML_MAX_BYTES), 0, b"", None
    with z.open(info) as f:
        while chunk := f.read(1 << 20):
            total += len(chunk)
            if total > limit:
                raise ValueError(f"{name} unpacks to more than its declared size")
            if dtd is None:
                dtd = _dtd_pattern(_xml_encoding(chunk[:4096], name))
            if dtd.search(tail + chunk):
                raise ValueError(f"{name} declares a DTD or entities, which DOCX files do not use")
            tail = chunk[-32:]
            yield chunk


def read_docx(path: Path, max_bytes: int | None = None) -> str:
    """Paragraphs (Heading N styles -> '#' * N) and tables (cells joined by ' | ') from word/document.xml. The XML is
    parsed incrementally: each top-level element of the body is converted and dropped as soon as it is complete."""
    _check_size(path, max_bytes)
    lines = []

    def para_text(p):
        return "".join(t.text or "" for t in p.iter(f"{W}t")).strip()

    with zipfile.ZipFile(path) as z:
        parser = ElementTree.XMLPullParser(events=("start", "end"))
        depth, body, in_body = 0, None, False

        def events():
            nonlocal depth, body, in_body
            for event, el in parser.read_events():
                if event == "start":
                    depth += 1
                    if depth == 2 and body is None and el.tag == f"{W}body":
                        body, in_body = el, True      # the first w:body child of the root (= root.find(w:body))
                    continue
                if depth == 2 and el is body:
                    in_body = False
                elif depth == 3 and in_body:
                    yield el
                    body.remove(el)
                depth -= 1

        for chunk in _docx_xml_chunks(z):
            parser.feed(chunk)
            for el in events():
                _docx_element(el, lines, para_text)
        parser.close()
        for el in events():
            _docx_element(el, lines, para_text)
    return "\n".join(lines)


def _docx_element(el, lines: list, para_text) -> None:
    """One top-level body element (a paragraph or a table) -> lines."""
    if el.tag == f"{W}p":
        text = para_text(el)
        if not text:
            lines.append("")
            return
        style = el.find(f"{W}pPr/{W}pStyle")
        level = 0
        if style is not None:
            m = re.match(r"(?i)(?:heading|titre|überschrift)\s*(\d)", style.get(f"{W}val", ""))
            level = int(m.group(1)) if m else (1 if style.get(f"{W}val", "").lower() == "title" else 0)
        lines += ["", "#" * min(level, 6) + " " + text, ""] if level else [text]
    elif el.tag == f"{W}tbl":
        lines.append("")
        for row in el.iter(f"{W}tr"):
            cells = [" ".join(para_text(p) for p in c.iter(f"{W}p")).strip() for c in row.iter(f"{W}tc")]
            if any(cells):
                lines.append(" | ".join(cells))
        lines.append("")


class _HTML(HTMLParser):
    BLOCK = {"p", "div", "br", "li", "tr", "section", "article", "table", "ul", "ol", "blockquote", "pre", "dd", "dt"}
    SKIP = {"script", "style", "noscript", "template", "svg", "head"}

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.out, self.skip, self.heading, self.title, self.in_title = [], 0, 0, "", False

    def handle_starttag(self, tag, attrs):
        if tag in self.SKIP:
            self.skip += 1
        elif tag == "title":
            self.in_title = True
        elif re.fullmatch(r"h[1-6]", tag):
            self.heading = int(tag[1])
            self.out.append("\n\n" + "#" * self.heading + " ")
        elif tag in self.BLOCK:
            self.out.append("\n")
        elif tag in ("td", "th"):
            self.out.append(" | ")

    def handle_endtag(self, tag):
        if tag in self.SKIP:
            self.skip = max(0, self.skip - 1)
        elif tag == "title":
            self.in_title = False
        elif re.fullmatch(r"h[1-6]", tag):
            self.heading = 0
            self.out.append("\n\n")
        elif tag in self.BLOCK:
            self.out.append("\n")

    def handle_data(self, data):
        if self.in_title:
            self.title += data
        elif not self.skip:
            self.out.append(re.sub(r"\s+", " ", data) if self.heading else data)


def read_html(path: Path, max_bytes: int | None = None) -> tuple[str, str]:
    p = _HTML()
    p.feed(read_text(path, max_bytes))
    text = "".join(p.out)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n[ \t]+", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip(), " ".join(p.title.split())


# ------------------------------------------------------------------------------------------ passages


def _kind(path: Path, code: bool) -> str | None:
    suffix = path.suffix.lower()
    if code and suffix in CODE_SUFFIXES:
        return "code"
    return SUFFIXES.get(suffix)


SYMLINK_OUTSIDE = "symbolic link to a file outside the indexed folder: not followed (use --follow-symlinks)"
SYMLINK_DIR = "symbolic link to a folder: not followed (use --follow-symlinks)"


def _inside(path: Path, root: Path) -> bool:
    return path == root or root in path.parents


def discover(root: Path, code: bool = False, follow_symlinks: bool = False, skipped: list | None = None) -> list[Path]:
    """Supported files under root (sorted). Hidden files and folders are skipped; with code=True also SKIP_DIRS.
    By default symbolic links to folders are not entered, and a file whose real path (resolve()) is outside
    root.resolve() is skipped; both are appended to `skipped` ({"path", "error"}). follow_symlinks=True follows every
    link (each real folder is walked once)."""
    if root.is_file():
        return [root] if _kind(root, code) else []
    real_root = root.resolve()
    files, seen = [], set()
    for dirpath, dirnames, filenames in os.walk(root, followlinks=follow_symlinks):
        here = Path(dirpath)
        if follow_symlinks:
            real = here.resolve()
            if real in seen:
                dirnames[:] = []
                continue
            seen.add(real)
        rel_dir = here.relative_to(root)
        keep = []
        for d in sorted(dirnames):
            if d.startswith(".") or (code and d in SKIP_DIRS):
                continue  # hidden folders (incl. the index itself); code mode: dependency and build folders
            if not follow_symlinks and (here / d).is_symlink():
                if skipped is not None:
                    skipped.append({"path": str(here / d), "error": SYMLINK_DIR})
                continue
            keep.append(d)
        dirnames[:] = keep
        for name in filenames:
            p = here / name
            if name.startswith(".") or not _kind(p, code) or not p.is_file():
                continue
            if not follow_symlinks and not _inside(p.resolve(), real_root):
                if skipped is not None:
                    skipped.append({"path": str(root / rel_dir / name), "error": SYMLINK_OUTSIDE})
                continue
            files.append(p)
    return sorted(files)


def load_jsonl(path: Path, source: str, max_bytes: int | None = None) -> list[dict]:
    """Pre-chunked passages: one JSON object per line with "title" and "text" (optional "source", "page"). Rows are
    used as they are (no re-chunking), in file order."""
    import json
    rows = []
    for n, line in enumerate(read_text(path, max_bytes).splitlines(), 1):
        if not line.strip():
            continue
        obj = json.loads(line)
        title, text = str(obj.get("title") or "").strip()[:MAX_TITLE_CHARS], str(obj.get("text") or "")
        if not title or not text.strip():
            raise ValueError(f"{path.name}:{n} needs non-empty title and text")
        row = {"title": title, "text": text, "source": str(obj.get("source") or f"{source}#{n}"), "heading": ""}
        if obj.get("page") is not None:
            row["page"] = obj["page"]
        rows.append(row)
    return rows


def load_document(path: Path, code: bool = False, rel: str | None = None, max_bytes: int | None = None) -> dict:
    """One file -> {kind, text, pages, title} (jsonl: + rows). max_bytes: the size cap (default max_file_bytes())."""
    kind = _kind(path, code)
    if kind is None:
        raise ValueError(f"unsupported file type: {path.name}")
    max_bytes = _limit(max_bytes)
    if kind == "jsonl":
        return {"kind": kind, "text": "", "pages": [], "title": path.stem,
                "rows": load_jsonl(path, str(path), max_bytes)}
    if kind == "code":
        text = read_text(path, max_bytes).replace("\r\n", "\n").replace("\x00", "")
        return {"kind": kind, "text": text, "pages": [], "title": rel or path.name}
    pages, title = [], ""
    if kind == "pdf":
        text, pages = read_pdf(path, max_bytes)
    elif kind == "docx":
        text = read_docx(path, max_bytes)
    elif kind == "html":
        text, title = read_html(path, max_bytes)
    else:
        text = read_text(path, max_bytes)
    text = text.replace("\r\n", "\n").replace("\x00", "")
    return {"kind": kind, "text": text, "pages": pages, "title": title or path.stem.replace("_", " ").strip()}


def page_of(pages: list[tuple[int, int]], offset: int) -> int | None:
    page = None
    for start, number in pages:
        if start > offset:
            break
        page = number
    return page


_HEADING = re.compile(r"^ {0,3}(#{1,6})[ \t]+(.+?)[ \t]*#*[ \t]*$")
_FENCE = re.compile(r"^ {0,3}(```|~~~)")


def sections(text: str) -> list[tuple[str, str, int]]:
    """Heading-scoped sections of Markdown-like text: [(heading path "H1 / H2", body, body start offset)]. Lines inside
    fenced code blocks are never headings. Text before the first heading has the heading ""."""
    out: list[tuple[str, str, int]] = []
    stack: list[tuple[int, str]] = []
    heading, start, buf, pos, fenced = "", 0, [], 0, False

    def flush():
        body = "".join(buf)
        if body.strip():
            out.append((heading, body, start))

    for line in text.splitlines(keepends=True):
        bare = line.rstrip("\n")
        if _FENCE.match(bare):
            fenced = not fenced
        m = None if fenced else _HEADING.match(bare)
        if m:
            flush()
            level = len(m.group(1))
            while stack and stack[-1][0] >= level:
                stack.pop()
            stack.append((level, m.group(2).strip()))
            heading = " / ".join(t for _, t in stack)
            buf, start = [], pos + len(line)
        else:
            buf.append(line)
        pos += len(line)
    flush()
    return out


def _locate(body: str, passage: str, cursor: int) -> int:
    """Offset of a passage inside its section body (split_text re-joins sentences with single spaces, so only a prefix
    of the passage is guaranteed to occur verbatim)."""
    for n in (40, 20, 10, 5):
        i = body.find(passage[:n].strip(), cursor)
        if i >= 0:
            return i
    return cursor


def code_chunks(text: str, max_chars: int) -> list[tuple[str, int]]:
    """Source code -> [(chunk, first line number)]: blocks separated by blank lines, packed greedily up to max_chars;
    a longer block is cut at line ends (a longer line is hard-cut). Line breaks are kept."""
    lines = text.split("\n")
    blocks: list[tuple[list[str], int]] = []
    cur: list[str] = []
    first = 1
    for n, line in enumerate(lines, 1):
        if line.strip():
            if not cur:
                first = n
            cur.append(line)
        elif cur:
            blocks.append((cur, first))
            cur = []
    if cur:
        blocks.append((cur, first))
    pieces: list[tuple[str, int]] = []
    for blines, start in blocks:
        part, pstart = "", start
        for k, line in enumerate(blines):
            while len(line) > max_chars:
                if part:
                    pieces.append((part, pstart))
                    part = ""
                pieces.append((line[:max_chars], start + k))
                line = line[max_chars:]
            if part and len(part) + 1 + len(line) > max_chars:
                pieces.append((part, pstart))
                part, pstart = "", start + k
            if not part:
                pstart = start + k
            part = f"{part}\n{line}" if part else line
        if part:
            pieces.append((part, pstart))
    chunks: list[tuple[str, int]] = []
    for piece, start in pieces:
        if chunks and len(chunks[-1][0]) + 2 + len(piece) <= max_chars:
            chunks[-1] = (chunks[-1][0] + "\n\n" + piece, chunks[-1][1])
        else:
            chunks.append((piece, start))
    return chunks


def passages(doc: dict, source: str, passage_chars: int = DEFAULT_PASSAGE_CHARS) -> list[dict]:
    """Split one document into corpus rows {title, text, source, page, heading}: heading-scoped sections, each cut at
    sentence ends into passages of at most passage_chars (plain text has no headings and is split by sentences only).
    Code files (code mode): chunk text = relative path + newline + chunk, with the first line number in "line"."""
    if doc["kind"] == "jsonl":
        return doc["rows"]
    from .core.chunk import split_text
    text = doc["text"]
    if not text.strip():
        return []
    if doc["kind"] == "code":
        rel = doc["title"][:MAX_TITLE_CHARS]
        return [{"title": rel, "text": f"{rel}\n{chunk}", "source": source, "heading": "", "line": line}
                for chunk, line in code_chunks(text, passage_chars) if chunk.strip()]
    rows = []
    has_h1 = re.search(r"(?m)^ {0,3}#[ \t]+\S", text) is not None  # an H1 names the document itself
    for heading, body, start in sections(text):
        lead = len(body) - len(body.lstrip())
        body = body.strip()
        cursor = 0
        for piece in split_text(body, passage_chars):
            piece = piece.strip()
            if not re.search(r"\w", piece):
                continue
            cursor = _locate(body, piece, cursor)
            offset = start + lead + cursor
            if heading and has_h1:
                title = heading
            else:
                title = doc["title"] + (f" / {heading}" if heading else "")
            row = {"title": title[:MAX_TITLE_CHARS], "text": piece, "source": source,
                   "heading": heading[:MAX_TITLE_CHARS]}
            if doc["pages"]:
                row["page"] = page_of(doc["pages"], offset)
            rows.append(row)
    return rows
