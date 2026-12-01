from __future__ import annotations

import re
import sys
import warnings
from collections import Counter
from functools import lru_cache

warnings.filterwarnings("ignore", message=".*langchain-experimental.*sunset.*")

import pymupdf
import pymupdf4llm
from langchain_core.embeddings import Embeddings
from langchain_experimental.text_splitter import SemanticChunker
from langchain_text_splitters import (
    MarkdownHeaderTextSplitter,
    RecursiveCharacterTextSplitter,
)

from rag_engine import config

# ----------------------------------------------------------------- settings
SEMANTIC_SPLIT = getattr(config, "SEMANTIC_SPLIT", True)
SEMANTIC_THRESHOLD = getattr(config, "SEMANTIC_THRESHOLD", "standard_deviation")
SEMANTIC_AMOUNT = getattr(config, "SEMANTIC_AMOUNT", 1.0)
PREPEND_BREADCRUMB = getattr(config, "PREPEND_BREADCRUMB", True)
DROP_TITLES = getattr(config, "DROP_TITLES", ("what to do", "what not to do", "what is new"))

MAX_WORDS = config.CHUNK_WORDS
OVERLAP_WORDS = config.CHUNK_OVERLAP
MIN_WORDS = config.MIN_CHUNK_WORDS
SOFT_MIN_WORDS = int(MAX_WORDS * 0.45)
TOLERANCE = 1.25                      # up to 1.25*MAX stays in one chunk

PAGE_MARK = "§§PAGE="
PAGE_RE = re.compile(r"§§PAGE=(\d+)§§")
HEADING_LINE = re.compile(r"^(#{1,6})\s+(.*)$", re.M)
NUMBERING = re.compile(r"^(\d+(?:\.\d+){0,3})\.?\s")
CAPTION = re.compile(r"^\W*(Recommendation Table|Table)\s+\d+", re.I)
REC_CAPTION = re.compile(r"^\W*Recommendation Table\s+\d+", re.I)
TABLE_LINE = re.compile(r"^\s*\|")
STOP_HEADING = re.compile(
    r"^#{1,6}\s+(?:\d+\.?\s*)?(references|supplementary data|author information|"
    r"data availability|acknowledg\w+|evidence tables|appendix)\b",
    re.I | re.M,
)
DROP_RE = [re.compile(t, re.I) for t in DROP_TITLES]


def _wc(text: str) -> int:
    return len(text.split())


def _norm_ws(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


# ------------------------------------------------------------- embeddings
@lru_cache(maxsize=1)
def get_model():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(config.EMBED_MODEL)


class E5Embeddings(Embeddings):
    """LangChain wrapper that keeps the e5 'passage:'/'query:' prefixes."""

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return get_model().encode(
            [config.PASSAGE_PREFIX + t for t in texts],
            normalize_embeddings=True, batch_size=64, show_progress_bar=False,
        ).tolist()

    def embed_query(self, text: str) -> list[float]:
        return get_model().encode(
            config.QUERY_PREFIX + text, normalize_embeddings=True
        ).tolist()


@lru_cache(maxsize=1)
def _semantic_chunker() -> SemanticChunker:
    return SemanticChunker(
        E5Embeddings(),
        breakpoint_threshold_type=SEMANTIC_THRESHOLD,
        breakpoint_threshold_amount=SEMANTIC_AMOUNT,
    )


_text_sizer = RecursiveCharacterTextSplitter(
    chunk_size=MAX_WORDS, chunk_overlap=OVERLAP_WORDS, length_function=_wc,
    separators=["\n\n", "\n", ". ", " ", ""],
)
_table_sizer = RecursiveCharacterTextSplitter(      # rows only, no mid-row cuts
    chunk_size=MAX_WORDS, chunk_overlap=0, length_function=_wc,
    separators=["\n\n", "\n"],
)
_header_splitter = MarkdownHeaderTextSplitter(
    headers_to_split_on=[("#", "h1"), ("##", "h2"), ("###", "h3"), ("####", "h4")],
    strip_headers=True,
)


# --------------------------------------------------------- PDF -> markdown
def _normalize_headings(md: str) -> str:
    """- heading depth comes from ESC numbering (4.2.1) rather than font size
    - bold markup stripped
    - table captions ("Recommendation Table 4 - ...", "Table 3 ...") and
      over-long 'headings' are demoted to plain text, so they do not become
      sections that swallow the prose that follows them."""
    def fix(m: re.Match) -> str:
        title = re.sub(r"[*_`]+", "", m.group(2)).strip()
        if not title:
            return ""
        if CAPTION.match(title):
            return f"\n{title}\n"
        if _wc(title) > 20:
            return title
        n = NUMBERING.match(title)
        level = min(n.group(1).count(".") + 1, 4) if n else min(len(m.group(1)), 4)
        return "#" * level + " " + title
    return HEADING_LINE.sub(fix, md)


_SUP = re.compile(r"(.)?<sup>([^<]*)</sup>", re.S)
_COPYRIGHT = re.compile(r"_?©_?\s*ESC\s*\d{4}")
_SEP_ROW = re.compile(r"[\s|:\-]+")


def _sup_repl(m: re.Match) -> str:
    """Drop footnote markers (Class a / Level b) and citation numbers, keep
    real superscripts such as kg/m^2."""
    prev, inner = m.group(1) or "", m.group(2).replace("*", "").strip()
    if re.fullmatch(r"[a-e]", inner):
        return prev
    if re.fullmatch(r"[\d,\u2013\u2014\-\s]+", inner):
        multi = len(re.sub(r"\D", "", inner)) >= 2 or re.search(r"[,\u2013\u2014\-]", inner)
        if multi or not prev.isalnum():
            return prev
    return f"{prev}^{inner}"


def _rewrite_table(rows: list[str]) -> list[str]:
    """Rebuild a markdown table: drop columns that are empty in every row
    (e.g. the stray '(c) ESC' column) and regenerate the separator row."""
    parsed = []
    for r in rows:
        r = r.strip()
        if _SEP_ROW.fullmatch(r):
            continue
        r = r[1:] if r.startswith("|") else r
        r = r[:-1] if r.endswith("|") else r
        parsed.append([c.strip() for c in r.split("|")])
    if not parsed:
        return []
    width = max(len(p) for p in parsed)
    keep = [j for j in range(width) if any(j < len(p) and p[j] for p in parsed)]
    if not keep:
        return []
    out = ["| " + " | ".join(p[j] if j < len(p) else "" for j in keep) + " |"
           for p in parsed]
    out.insert(1, "|" + "---|" * len(keep))
    return out


def _clean_page(md: str) -> str:
    md = _COPYRIGHT.sub("", md)
    md = md.replace("<br>", " ").replace("<br/>", " ")
    md = _SUP.sub(_sup_repl, md)
    md = re.sub(r"</?sub>", "", md)
    md = md.replace("**", "")
    lines = [l.rstrip() for l in md.splitlines()]
    out: list[str] = []
    i = 0
    while i < len(lines):
        if lines[i].lstrip().startswith("|"):
            j = i
            while j < len(lines) and lines[j].lstrip().startswith("|"):
                j += 1
            out.extend(_rewrite_table(lines[i:j]))
            i = j
        else:
            out.append(lines[i])
            i += 1
    return "\n".join(out)


def pdf_to_markdown(path, skip_pages: list[int]) -> tuple[str, dict[int, str]]:
    """Returns (markdown with page markers, {page_no: normalized page text})."""
    doc = pymupdf.open(path)
    n_total = len(doc)
    skip = set(skip_pages)
    pages = [i for i in range(n_total) if (i + 1) not in skip]

    # No hdr_info: to_markdown detects heading levels itself (the
    # IdentifyHeaders helper is not exposed in recent pymupdf4llm versions).
    try:
        page_chunks = pymupdf4llm.to_markdown(
            doc, pages=pages, page_chunks=True,
            header=False, footer=False, write_images=False,
        )
    except TypeError:
        page_chunks = pymupdf4llm.to_markdown(doc, pages=pages, page_chunks=True)

    parts, page_text = [], {}
    for pno, pc in zip(pages, page_chunks):
        md = _normalize_headings(_clean_page(pc["text"]))
        stop = STOP_HEADING.search(md) if pno >= 0.4 * n_total else None
        if stop:                                  # references etc. -> end of doc
            md = md[:stop.start()]
        page_text[pno + 1] = _norm_ws(md)
        parts.append(f"\n\n{PAGE_MARK}{pno + 1}§§\n\n{md}")
        if stop:
            break
    doc.close()
    return "".join(parts), page_text


# --------------------------------------------------------------- sections
def build_sections(markdown: str, first_page: int) -> list[dict]:
    sections, cur = [], first_page
    for d in _header_splitter.split_text(markdown):
        raw = d.page_content
        marks = [int(x) for x in PAGE_RE.findall(raw)]
        p0 = marks[0] if raw.lstrip().startswith(PAGE_MARK) and marks else cur
        if marks:
            cur = marks[-1]
        text = PAGE_RE.sub("", raw).strip()
        path = [d.metadata[k] for k in ("h1", "h2", "h3", "h4") if k in d.metadata]
        if text:
            sections.append({"path": path, "text": text, "p0": p0, "p1": cur})

    # front matter: start at the first numbered top-level section
    first = next((i for i, s in enumerate(sections)
                  if s["path"] and re.match(r"^\d+\.?\s", s["path"][0])), 0)
    sections = sections[first:]

    # drop sections that duplicate other content
    sections = [s for s in sections
                if not any(r.search(p) for r in DROP_RE for p in s["path"])]

    # fold tiny sections into the previous one so their content isn't lost
    merged: list[dict] = []
    for s in sections:
        if merged and _wc(s["text"]) < MIN_WORDS:
            title = s["path"][-1] if s["path"] else ""
            merged[-1]["text"] += "\n\n" + (title + "\n" if title else "") + s["text"]
            merged[-1]["p1"] = s["p1"]
        else:
            merged.append(s)
    return merged


def segment_section(text: str) -> list[tuple[str, str]]:
    """Split a section into [("text", prose), ("table", caption + table), ...]."""
    lines = text.splitlines()
    segs: list[tuple[str, str]] = []
    buf: list[str] = []

    def flush():
        t = "\n".join(buf).strip()
        if t:
            segs.append(("text", t))
        buf.clear()

    i = 0
    while i < len(lines):
        if TABLE_LINE.match(lines[i]):
            j = i
            while j < len(lines) and TABLE_LINE.match(lines[j]):
                j += 1
            caption = ""
            while buf and not buf[-1].strip():
                buf.pop()
            if buf and CAPTION.match(buf[-1]):
                caption = buf.pop() + "\n"
            flush()
            segs.append(("table", caption + "\n".join(lines[i:j])))
            i = j
        else:
            buf.append(lines[i])
            i += 1
    flush()
    return segs


# ---------------------------------------------------------------- chunking
def _merge_small(pieces: list[str], joiner: str) -> list[str]:
    out: list[str] = []
    for p in pieces:
        if (out and (_wc(out[-1]) < SOFT_MIN_WORDS or _wc(p) < MIN_WORDS)
                and _wc(out[-1]) + _wc(p) <= MAX_WORDS):
            out[-1] += joiner + p
        else:
            out.append(p)
    return out


def split_text(text: str) -> list[str]:
    if _wc(text) <= MAX_WORDS * TOLERANCE:
        return [text]
    pieces = _semantic_chunker().split_text(text) if SEMANTIC_SPLIT else [text]
    sized: list[str] = []
    for p in pieces:
        sized.extend([p] if _wc(p) <= MAX_WORDS else _text_sizer.split_text(p))
    return _merge_small(sized, " ")


def split_table(seg: str) -> list[str]:
    if _wc(seg) <= MAX_WORDS * TOLERANCE:
        return [seg]
    lines = seg.splitlines()
    k = next((i for i, l in enumerate(lines) if TABLE_LINE.match(l)), 0)
    caption = [lines[0]] if lines and CAPTION.match(lines[0]) else []
    cols: list[str] = []
    if len(lines) > k + 1 and "-" in lines[k + 1] and re.fullmatch(r"[\s|:\-]+", lines[k + 1]):
        cols = lines[k:k + 2]                        # column names + separator row
    header = caption + cols

    pieces = _merge_small(_table_sizer.split_text(seg), "\n")
    out = [pieces[0]]
    for p in pieces[1:]:                              # repeat header in later chunks
        out.append("\n".join(header) + "\n" + p if header else p)
    return out


def _locate_page(snippet: str, p0: int, p1: int, page_text: dict[int, str]) -> int:
    snippet = _norm_ws(snippet)[:80]
    for p in range(p0, p1 + 1):
        if snippet and snippet in page_text.get(p, ""):
            return p
    return p0


def chunk_document(doc_cfg: dict) -> list[dict]:
    path = config.DOCS_DIR / doc_cfg["file"]
    if not path.exists():
        print(f"[WARN] missing file: {path}", file=sys.stderr)
        return []

    markdown, page_text = pdf_to_markdown(path, doc_cfg.get("skip_pages", []))
    if not page_text:
        return []
    sections = build_sections(markdown, min(page_text))

    short_title = re.sub(r"^\d{4} ESC Guidelines for the management of ", "", doc_cfg["title"])
    chunks: list[dict] = []

    for sec in sections:
        breadcrumb = " > ".join(sec["path"])
        for kind, seg in segment_section(sec["text"]):
            caption = ""
            if kind == "table":
                pieces = split_table(seg)
                ctype = "recommendation" if REC_CAPTION.match(seg) else "table"
                if CAPTION.match(seg):
                    caption = seg.splitlines()[0].strip()
            else:
                pieces, ctype = split_text(seg), "text"

            for body in pieces:
                body = body.strip()
                n_words = _wc(body)
                if not body or (ctype == "text" and n_words < MIN_WORDS):
                    continue
                text = (f"{short_title} | {breadcrumb}\n{body}"
                        if PREPEND_BREADCRUMB and breadcrumb else body)
                chunks.append({
                    "doc_id": doc_cfg["id"],
                    "title": doc_cfg["title"],
                    "year": doc_cfg["year"],
                    "doc_type": doc_cfg["doc_type"],
                    "lang": doc_cfg["lang"],
                    "section": sec["path"][-1] if sec["path"] else "",
                    "section_path": sec["path"],
                    "chunk_type": ctype,
                    "caption": caption,
                    "page_start": _locate_page(body, sec["p0"], sec["p1"], page_text),
                    "page_end": _locate_page(body[-80:], sec["p0"], sec["p1"], page_text),
                    "n_words": n_words,
                    "text": text,
                })

    for i, c in enumerate(chunks):
        c["chunk_id"] = f"{doc_cfg['id']}_{i:04d}"
    return chunks


def load_all_chunks() -> list[dict]:
    all_chunks: list[dict] = []
    for d in config.DOCS:
        cs = chunk_document(d)
        print(f"  {d['id']}: {len(cs)} chunks")
        all_chunks.extend(cs)
    return all_chunks


# --------------------------------------------------------------- debugging
if __name__ == "__main__":
    # python -m rag_engine.chunking                       -> stats + sample chunks
    # python -m rag_engine.chunking --outline             -> section outline per document
    # python -m rag_engine.chunking --page DOC_ID N       -> markdown of PDF page N
    # python -m rag_engine.chunking --show TYPE           -> print 2 chunks of that type
    #                                                        (text | table | recommendation)
    if "--page" in sys.argv:
        i = sys.argv.index("--page")
        d = next(x for x in config.DOCS if x["id"] == sys.argv[i + 1])
        pdf = pymupdf.open(config.DOCS_DIR / d["file"])
        print(_normalize_headings(_clean_page(
            pymupdf4llm.to_markdown(pdf, pages=[int(sys.argv[i + 2]) - 1]))))
    elif "--show" in sys.argv:
        want = sys.argv[sys.argv.index("--show") + 1]
        shown = 0
        for c in load_all_chunks():
            if c["chunk_type"] == want and shown < 2:
                print("\n---", c["chunk_id"], c["section_path"], f"p{c['page_start']}-{c['page_end']}")
                print(c["text"])
                shown += 1
    elif "--outline" in sys.argv:
        for d in config.DOCS:
            md, pt = pdf_to_markdown(config.DOCS_DIR / d["file"], d.get("skip_pages", []))
            print(f"\n== {d['id']}   (text words | table words)")
            for s in build_sections(md, min(pt)):
                segs = segment_section(s["text"])
                tw = sum(_wc(t) for k, t in segs if k == "text")
                bw = sum(_wc(t) for k, t in segs if k == "table")
                print(f"p{s['p0']}-{s['p1']}  {tw:>5}t {bw:>5}b  {' > '.join(s['path'])}")
    else:
        chunks = load_all_chunks()
        words = [c["n_words"] for c in chunks]
        print(f"\nTotal {len(chunks)} chunks | words min/avg/max = "
              f"{min(words)}/{sum(words) // len(words)}/{max(words)}")
        print("by type:", Counter(c["chunk_type"] for c in chunks))
        mid = len(chunks) // 2
        for c in chunks[mid:mid + 2]:
            print("\n---", c["chunk_id"], c["section_path"], f"p{c['page_start']}-{c['page_end']}")
            print(c["text"][:600])