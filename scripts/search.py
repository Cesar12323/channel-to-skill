"""Atom: retrieval over a mind's corpus.

Single responsibility: given a question, find the most relevant PASSAGES
across all transcripts and return video + timestamp + deep link + snippet, so
an agent can cite the moment something was said instead of paraphrasing a
distilled summary.

Three rankings, fused with Reciprocal Rank Fusion:

  keywords   BM25 Okapi. Always available, pure Python, no dependencies.
  title      How well the question matches a video's title, which captures
             what a video is ABOUT rather than where a word happens to be dense.
  meaning    Cosine over sentence embeddings. Optional, via fastembed; catches
             paraphrases and crosses languages. Absent or stale, the other two
             carry the query.

RRF is used because the three scores live on incompatible scales (BM25 is
unbounded, cosine is [-1, 1]); fusing by rank avoids normalising between them.
The trade-off is that rank fusion discards how far ahead a hit was, which
matters when checking a quote verbatim — hence `exact`, which uses keywords
alone.

Blocks and their tokens are cached in .search_cache.json, keyed by a
fingerprint of the source files, so any fetch invalidates it automatically.

Usage:
  python search.py <mind-dir> "how do I configure pinecone" [--k 5]
  python search.py <mind-dir> "exact sentence to locate" --exact
  python search.py <mind-dir> --index     # (re)builds the semantic layer
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import console  # noqa: E402
console.setup()
import source_md  # noqa: E402

_EMB_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
_CACHE_FILE = ".search_cache.json"

# Cosine similarity always has a nearest neighbour, so an off-topic question
# still returns its least unrelated passage. Below this similarity a semantic
# hit is treated as no hit. Sampled with the model above, off-topic questions
# peaked at 0.36 and on-topic ones bottomed at 0.41, including cross-language
# ones; 0.38 sits between. That was one corpus and one model, so treat it as a
# default and override it with --floor where a channel behaves differently.
DEFAULT_SEMANTIC_FLOOR = 0.38

# A query term must carry at least this much IDF before it may match a title.
# Under BM25's idf = log(1 + (N - df + 0.5) / (df + 0.5)), 1.0 is where a term
# appears in roughly 37% of blocks; past that it cannot indicate which video is
# relevant, and matching on it alone ("how", "for") produces false hits.
MIN_TITLE_IDF = 1.0

# How deep to take each ranking before fusing. Fusion only ever reorders the
# head, so a longer tail costs memory without changing the outcome.
CANDIDATE_DEPTH = 50

# A keyword hit this many times stronger than the runner-up is effectively
# verbatim; if fusion then hides it, the caller is told --exact would show it.
VERBATIM_DOMINANCE = 2.0

# Enough of a passage to judge relevance without reprinting the transcript.
SNIPPET_CHARS = 280

_re_word = re.compile(r"[a-zàèéìòù0-9][a-zàèéìòù0-9'\-]{1,}", re.IGNORECASE)
_re_time = re.compile(r"\*\*\[(\d{1,3}:\d{2})\]\*\*")


def _tokenize(text: str) -> list[str]:
    return [w.lower() for w in _re_word.findall(text)]


def _blocks_from_sources(root: Path, meta: dict) -> list[dict]:
    """Splits each transcript into the blocks delimited by **[mm:ss]**."""
    out = []
    for v in meta.get("videos", []):
        if v.get("transcript_source") == "none":
            continue
        p = root / Path(v["file"])
        if not p.exists():
            continue
        body = source_md.transcript_body(
            p.read_text(encoding="utf-8", errors="replace"))
        markers = list(_re_time.finditer(body))
        if not markers:
            out.append({"video": v["title"], "url": v["url"], "time": "00:00",
                        "text": body.strip()[:1200]})
            continue
        for i, m in enumerate(markers):
            start = m.end()
            end = markers[i + 1].start() if i + 1 < len(markers) else len(body)
            piece = body[start:end].strip()
            if len(piece) > 25:
                out.append({"video": v["title"], "url": v["url"],
                            "time": m.group(1), "text": piece})
    return out


# ------------------------------------------------------------------- cache

def _corpus_stamp(root: Path, meta: dict) -> str:
    """Fingerprint of the source FILES (size+mtime): any fetch that touches a
    source invalidates the block cache without content hashing."""
    parts = []
    for v in meta.get("videos", []):
        p = root / Path(v["file"])
        if p.exists():
            st = p.stat()
            parts.append(f"{v['file']}|{st.st_size}|{st.st_mtime_ns}")
    return hashlib.md5("\n".join(parts).encode("utf-8")).hexdigest()


def _load_blocks(root: Path) -> tuple[list[dict], list[list[str]]]:
    """Blocks + tokenized blocks, from cache when fresh. Rebuilding both on
    every query costs seconds on a large corpus; the cache is rewritten only
    when the sources change."""
    meta = json.loads((root / "meta.json").read_text(encoding="utf-8"))
    stamp = _corpus_stamp(root, meta)
    cache_path = root / _CACHE_FILE
    if cache_path.exists():
        try:
            cache = json.loads(cache_path.read_text(encoding="utf-8"))
            if cache.get("stamp") == stamp:
                return cache["blocks"], cache["tokens"]
        except Exception:
            pass
    blocks = _blocks_from_sources(root, meta)
    tokens = [_tokenize(b["text"]) for b in blocks]
    try:
        cache_path.write_text(json.dumps(
            {"stamp": stamp, "blocks": blocks, "tokens": tokens},
            ensure_ascii=False), encoding="utf-8")
    except OSError:
        pass                                  # read-only dir: query still works
    return blocks, tokens


def _link_at_time(url: str, mmss: str) -> str:
    a, b = mmss.split(":")
    sep = "&" if "?" in url else "?"
    return f"{url}{sep}t={int(a)*60+int(b)}s"


class BM25:
    def __init__(self, documents: list[list[str]], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.documents = documents
        self.n = len(documents)
        self.lengths = [len(d) for d in documents]
        self.avg_len = sum(self.lengths) / max(self.n, 1)
        self.freqs = [Counter(d) for d in documents]
        doc_count = Counter()
        for d in documents:
            doc_count.update(set(d))
        self.idf = {t: math.log(1 + (self.n - c + 0.5) / (c + 0.5))
                    for t, c in doc_count.items()}
        self.postings = defaultdict(list)
        for i, freq in enumerate(self.freqs):
            for t in freq:
                self.postings[t].append(i)

    def search(self, query_tokens: list[str], k: int = 5) -> list[tuple[int, float]]:
        scores = defaultdict(float)
        for t in query_tokens:
            if t not in self.idf:
                continue
            idf = self.idf[t]
            for i in self.postings[t]:
                f = self.freqs[i][t]
                denom = f + self.k1 * (1 - self.b + self.b * self.lengths[i] / self.avg_len)
                scores[i] += idf * (f * (self.k1 + 1)) / denom
        return sorted(scores.items(), key=lambda x: x[1], reverse=True)[:k]


# ---------------------------------------------------------------- semantic

_embedder = None


def _get_embedder():
    """The shared embedding model, loaded on first use.

    Constructing it reads the ONNX weights from disk, which costs far more than
    a query does; the model is stateless, so one instance serves the process."""
    global _embedder
    if _embedder is None:
        from fastembed import TextEmbedding
        _embedder = TextEmbedding(_EMB_MODEL)
    return _embedder


def _fastembed_available() -> bool:
    try:
        import fastembed  # noqa: F401
        return True
    except Exception:
        return False


def _corpus_fingerprint(blocks: list[dict]) -> str:
    """Hash of the blocks: if the corpus changes, the semantic index is stale."""
    material = "\n".join(f"{b['video']}|{b['time']}|{len(b['text'])}" for b in blocks)
    return hashlib.md5(material.encode("utf-8")).hexdigest()


def build_semantic_index(root: str | Path) -> bool:
    """Embeds all blocks → embeddings.npy + emb_meta.json. Requires fastembed;
    returns False (without errors) when absent."""
    if not _fastembed_available():
        return False
    import numpy as np

    root = Path(root)
    blocks, _tokens = _load_blocks(root)
    if not blocks:
        return False
    model = _get_embedder()
    vectors = np.array(list(model.embed([b["text"] for b in blocks])),
                       dtype=np.float32)
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True) + 1e-9
    np.save(root / "embeddings.npy", vectors)
    (root / "emb_meta.json").write_text(json.dumps({
        "model": _EMB_MODEL, "blocks": len(blocks),
        "corpus_hash": _corpus_fingerprint(blocks),
    }, indent=2), encoding="utf-8")
    return True


def _load_semantic(root: Path, blocks: list[dict]):
    """Ready-to-use vectors, or None if: fastembed absent, index absent, or
    index stale versus the corpus (degrade to BM25)."""
    meta_path = root / "emb_meta.json"
    vectors_path = root / "embeddings.npy"
    if not (meta_path.exists() and vectors_path.exists()
            and _fastembed_available()):
        return None
    try:
        emb_meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if emb_meta.get("corpus_hash") != _corpus_fingerprint(blocks):
            print("… semantic index stale (corpus changed): using BM25 only."
                  " Rebuild with --index.", file=sys.stderr)
            return None
        import numpy as np
        vectors = np.load(vectors_path)
        if len(vectors) != len(blocks):
            return None
        return vectors
    except Exception:
        return None


def _rrf(rankings: list[list[int]], k: int = 60) -> dict[int, float]:
    """Reciprocal Rank Fusion: merges rankings without score normalization."""
    scores: dict[int, float] = defaultdict(float)
    for ranking in rankings:
        for rank, index in enumerate(ranking):
            scores[index] += 1.0 / (k + rank + 1)
    return scores


def _title_ranking(blocks: list[dict], query_tokens: list[str],
                   idf: dict[str, float]) -> list[int]:
    """Blocks ranked by how well the question matches their video's title.

    A title states what a video is about, which keyword density inside a single
    block cannot: a passing mention can be denser than the video devoted to the
    subject. Matches are weighted by BM25's IDF, reusing the statistics it has
    already computed, and terms too common to identify a video are ignored
    rather than merely down-weighted, since one of them matching is not
    evidence of anything."""
    informative = {term for term in query_tokens
                   if idf.get(term, 0.0) >= MIN_TITLE_IDF}
    if not informative:
        return []
    scores: dict[int, float] = {}
    for index, block in enumerate(blocks):
        matched = informative & set(_tokenize(block["video"]))
        if matched:
            scores[index] = sum(idf.get(term, 0.0) for term in matched)
    return sorted(scores, key=scores.get, reverse=True)


# ------------------------------------------------------------------- query

def query(root: str | Path, question: str, k: int = 5,
          video: str | None = None, exact: bool = False,
          notes: list[str] | None = None,
          floor: float = DEFAULT_SEMANTIC_FLOOR) -> list[dict]:
    """Best passages for `question`, optionally restricted to one video.

    Keywords, title match and embeddings are fused by rank. Any of the three
    may be unavailable — no semantic index, no informative term in the title —
    and the rest carry the query, so there is one code path rather than a
    branch per combination.

    With `exact`, keywords rank alone. Rank fusion is deliberately blind to
    margin, so a verbatim hit that leads the keyword ranking by a wide score
    gap sits only one rank ahead and can be outvoted; that is the right
    trade when asking a question and the wrong one when locating a sentence
    you already have. Which of the two is wanted is not recoverable from the
    query, so it stays an argument rather than a guess.

    If `notes` is given, advisory messages are appended to it. They never
    affect the results.
    """
    root = Path(root)
    blocks, tokens = _load_blocks(root)
    if not blocks:
        return []

    # A video filter narrows the candidates but not the statistics: IDF stays
    # relative to the whole channel, and the embedding rows keep their offsets.
    selected: set[int] | None = None
    if video:
        needle = video.lower()
        selected = {index for index, block in enumerate(blocks)
                    if needle in block["video"].lower()}
        if not selected:
            return []

    def within_selection(ranking):
        return [index for index in ranking
                if selected is None or index in selected][:CANDIDATE_DEPTH]

    engine = BM25(tokens)
    query_tokens = _tokenize(question)
    # Filtering to one video can discard most of the head, so scan everything.
    depth = CANDIDATE_DEPTH if selected is None else len(blocks)
    keyword_hits = [(index, score)
                    for index, score in engine.search(query_tokens, k=depth)
                    if selected is None or index in selected]

    rankings = [within_selection([index for index, _ in keyword_hits])]
    method = "bm25"

    if not exact:
        by_title = within_selection(
            _title_ranking(blocks, query_tokens, engine.idf))
        if by_title:
            rankings.append(by_title)
            method = "bm25+title"

    vectors = None if exact else _load_semantic(root, blocks)
    if vectors is not None:
        import numpy as np
        question_vector = np.array(list(_get_embedder().embed([question]))[0],
                                   dtype=np.float32)
        question_vector /= np.linalg.norm(question_vector) + 1e-9
        similarity = vectors @ question_vector
        by_meaning = within_selection([int(index)
                                       for index in np.argsort(-similarity)
                                       if similarity[index] >= floor])
        if by_meaning:
            rankings.append(by_meaning)
            method = "hybrid"

    if len(rankings) > 1:
        fused = _rrf(rankings)
        ranked = sorted(fused.items(), key=lambda item: item[1], reverse=True)[:k]
    else:
        ranked = keyword_hits[:k]

    if notes is not None:
        note = _hidden_verbatim_note(blocks, keyword_hits,
                                     {index for index, _ in ranked})
        if note:
            notes.append(note)

    results = []
    for index, score in ranked:
        block = blocks[index]
        results.append({
            "video": block["video"], "time": block["time"],
            "link": _link_at_time(block["url"], block["time"]),
            "score": round(float(score), 4), "method": method,
            "snippet": re.sub(r"\s+", " ", block["text"])[:SNIPPET_CHARS],
        })
    return results


def _hidden_verbatim_note(blocks: list[dict],
                          keyword_hits: list[tuple[int, float]],
                          shown: set[int]) -> str | None:
    """Warn when fusion dropped a hit the keyword ranking was certain about.

    Weighting the rankings cannot fix this in general: a dominant BM25 score
    means the words are dense here, which is decisive for a quotation and
    misleading for a paraphrase, and nothing in the corpus distinguishes the
    two intents. So the ranking is left alone and the caller is told instead."""
    if len(keyword_hits) < 2:
        return None
    (best_index, best_score), (_, runner_up) = keyword_hits[0], keyword_hits[1]
    if best_index in shown or runner_up <= 0:
        return None
    if best_score < VERBATIM_DOMINANCE * runner_up:
        return None
    block = blocks[best_index]
    return (f"a stronger keyword match was outranked by meaning: "
            f"{block['video']} [{block['time']}] — repeat with --exact to see it")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="search.py",
        description="Search this mind's corpus: question -> video + [mm:ss] + deep link.")
    parser.add_argument("mind_dir", help="the <channel>-mind directory (usually '.')")
    parser.add_argument("question", nargs="?", default=None,
                        help="what to look for")
    parser.add_argument("--k", type=int, default=5,
                        help="how many passages to return (default: 5)")
    parser.add_argument("--video", default=None, metavar="TEXT",
                        help="only search videos whose title contains TEXT")
    parser.add_argument("--exact", action="store_true",
                        help="BM25 only: use when VERIFYING a quote you already "
                             "have (keyword precision beats meaning here)")
    parser.add_argument("--floor", type=float, default=DEFAULT_SEMANTIC_FLOOR,
                        metavar="COS",
                        help=f"minimum cosine for a semantic hit "
                             f"(default: {DEFAULT_SEMANTIC_FLOOR}; lower = more recall, "
                             f"more noise on off-topic questions)")
    parser.add_argument("--index", action="store_true",
                        help="(re)build the semantic layer, then exit")
    opts = parser.parse_args(argv)

    if opts.index:
        if build_semantic_index(opts.mind_dir):
            print("semantic index built (embeddings.npy)")
        else:
            print("fastembed not installed (pip install fastembed) or empty corpus")
        return 0

    if not opts.question:
        parser.error("a question is required (or use --index)")

    notes: list[str] = []
    results = query(opts.mind_dir, opts.question, opts.k,
                    video=opts.video, exact=opts.exact, notes=notes,
                    floor=opts.floor)
    if not results:
        # Say it. Printing nothing is indistinguishable from a crash, and the
        # caller cannot tell "not in this corpus" from "something went wrong".
        scope = f" in videos matching {opts.video!r}" if opts.video else ""
        print(f"No results for {opts.question!r}{scope}.")
        print("  The corpus may simply not cover it — check meta.json for what it holds.")
        if not _fastembed_available():
            print("  Search is BM25 only: it matches WORDS, not meaning, and does not")
            print("  cross languages. `pip install fastembed` then `--index` to fix that.")
        return 1

    for r in results:
        print(f"[{r['method']}:{r['score']}] {r['video']}  [{r['time']}]  {r['link']}")
        print(f"    {r['snippet']}\n")
    for note in notes:
        print(f"note: {note}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
