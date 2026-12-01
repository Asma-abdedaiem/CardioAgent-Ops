import json
import re
import statistics
from pathlib import Path

from rag_engine import config
from rag_engine.retriever import retrieve

K_MAX = 5
# Set to -1 if your ingestion stores 0-based page numbers (citations are 1-based PDF pages).
PAGE_OFFSET = 0

FILE_RE = re.compile(r"[\w\-]+\.pdf", re.IGNORECASE)
PAGE_RE = re.compile(r"\bpp?\.\s*(\d+)(?:\s*[-–]\s*(\d+))?")


def norm(name: str) -> str:
    """Lowercase stem without folder or .pdf, so 'data/Hypertension_2024.pdf' == 'hypertension_2024'."""
    return Path(name).stem.lower()


def parse_source(source_section: str) -> tuple[str, set[int]]:
    m = FILE_RE.search(source_section)
    if not m:
        raise ValueError(f"No PDF filename in source_section: {source_section!r}")
    pages: set[int] = set()
    for start, end in PAGE_RE.findall(source_section):
        lo = int(start)
        hi = int(end) if end else lo
        pages.update(range(lo + PAGE_OFFSET, hi + PAGE_OFFSET + 1))
    if not pages:
        raise ValueError(f"No pages in source_section: {source_section!r}")
    return norm(m.group(0)), pages


def is_match(chunk, exp_stem: str, exp_pages: set[int]) -> bool:
    same_doc = norm(chunk.doc_id) == exp_stem or norm(chunk.title) == exp_stem
    overlaps = any(chunk.page_start <= p <= chunk.page_end for p in exp_pages)
    return same_doc and overlaps


def main() -> None:
    questions = json.loads((Path(__file__).parent / "eval_questions.json").read_text("utf-8"))
    ranks, hit_scores, miss_scores = [], [], []

    for item in questions:
        q = item["question"]
        exp_stem, exp_pages = parse_source(item["source_section"])
        hits = retrieve(q, top_k=K_MAX, score_threshold=0.0)

        rank = next((i for i, h in enumerate(hits, 1) if is_match(h, exp_stem, exp_pages)), None)
        ranks.append(rank)
        if hits:
            (hit_scores if rank == 1 else miss_scores).append(hits[0].score)
        print(f"{'OK ' if rank else 'MISS'} rank={rank}  {q[:70]}")
        if not rank:
            print(f"     expected: {exp_stem} pages {sorted(exp_pages)}")
            for h in hits[:3]:
                print(f"     got: {h.doc_id} p.{h.page_start}-{h.page_end} "
                      f"score={h.score:.3f} | {h.text[:60]!r}")

    n = len(ranks)
    print(f"\nChunk size: {config.CHUNK_WORDS} words | collection: {config.COLLECTION}")
    for k in (1, 3, 5):
        print(f"Hit@{k}: {sum(1 for r in ranks if r and r <= k) / n:.2f}")
    print(f"MRR:   {sum(1 / r for r in ranks if r) / n:.3f}")
    if hit_scores and miss_scores:
        print(f"Top-1 score when correct: {statistics.mean(hit_scores):.3f} | "
              f"when wrong: {statistics.mean(miss_scores):.3f}  <- use this to pick SCORE_THRESHOLD")


if __name__ == "__main__":
    main()