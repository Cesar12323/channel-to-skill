"""Atom: HYBRID retrieval over the corpus (the skill becomes a RAG agent).

Single responsibility: given a question, find the most relevant PASSAGES
across all transcripts and return video + timestamp + deep-link + snippet.
So the agent does not answer from distilled summaries alone: it retrieves the
exact moment the creator said that thing and cites it.

Two layers:
  BM25 Okapi   always available, pure Python, no dependencies.
  semantic     OPTIONAL via fastembed (multilingual MiniLM): catches synonyms
               BM25 cannot see ("cost" also finds "pricing"). If fastembed is
               missing or the index is stale → silent degradation to pure
               BM25. The two rankings are fused with RRF (Reciprocal Rank
               Fusion): no fragile normalization across different scales.

Disk cache: parsing every source file and tokenizing the corpus on each query
is wasted work — blocks + tokens are cached in .search_cache.json, keyed by a
fingerprint of the source files (size+mtime), so any fetch invalidates it
automatically.

Usage:
  python search.py <mind-dir> "how do I configure pinecone" [--k 5]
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

# Cosine similarity ALWAYS has a nearest neighbour: vector space has no notion
# of "no match", so without a floor an off-topic question returns the least
# unrelated passage with a confident-looking score. Installing fastembed used to
# silently defeat the "no results" message that BM25 alone got right.
#
# Measured on a 28-video corpus with the model above (max cosine per query):
#   off-topic  (bitcoin / diesel engines / pizza dough)   0.148 - 0.355
#   on-topic   (incl. Italian questions on English video) 0.409 - 0.686
# 0.38 sits in that gap, above the worst off-topic and below the weakest
# on-topic. It is calibrated on ONE corpus and ONE model, so it is a default,
# not a law — override with --floor if a channel behaves differently.
_SEMANTIC_FLOOR = 0.38

# A query term must carry this much IDF before it may match a video TITLE.
# With BM25's idf = log(1 + (N-df+0.5)/(df+0.5)), 1.0 is the point where a term
# appears in roughly 37% of blocks — beyond that it cannot indicate WHICH video
# is relevant. Derived from the formula, not tuned against a channel.
_MIN_TITLE_IDF = 1.0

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
    """Loads the ONNX model once per process, not once per query.

    It was being instantiated inside query(), so every hybrid search reloaded
    the model from disk: 1570 ms against 35 ms for BM25 alone, a 45x penalty
    for nothing. The model is stateless, so one instance serves every call."""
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
    """Blocks ranked by how well the query matches their VIDEO TITLE.

    "what is the mog chart" must surface the video CALLED that, not a block
    elsewhere that happens to say "mog" three times — BM25 scores density
    inside a 60s block and has no notion of what a video is ABOUT.

    Titles are written by the creator and are highly indicative. Matches are
    weighted with BM25's own IDF (reused, not re-derived) so "the" cannot
    count as much as "mog".

    Uninformative query terms are dropped outright rather than merely
    down-weighted: "how do I fix a diesel turbocharger" matched the title
    "How to Debloat (Every REAL Method)" on the single word "how" and returned
    it for a question the corpus knows nothing about. With BM25's IDF formula
    the cut below corresponds to "present in more than ~37% of blocks", i.e. a
    term that says nothing about WHICH video is relevant. Measured here:
    the 0.03 · you 0.03 · for 0.28 · get 0.71 · how 0.97 | nose 2.73 ·
    hypergamy 2.95 · chart 3.10 · fix 3.29 — the gap is wide."""
    wanted = {t for t in query_tokens if idf.get(t, 0.0) >= _MIN_TITLE_IDF}
    if not wanted:
        return []
    scores: dict[int, float] = {}
    for i, b in enumerate(blocks):
        hit = wanted & set(_tokenize(b["video"]))
        if hit:
            scores[i] = sum(idf.get(t, 0.0) for t in hit)
    return [i for i, _ in sorted(scores.items(), key=lambda x: x[1], reverse=True)]


# ------------------------------------------------------------------- query

def query(root: str | Path, question: str, k: int = 5,
          video: str | None = None, exact: bool = False,
          notes: list[str] | None = None,
          floor: float = _SEMANTIC_FLOOR) -> list[dict]:
    """Best passages for `question`, optionally restricted to one video.

    Up to three rankings are fused with RRF: BM25 (words), title match (what a
    video is ABOUT), and embeddings (meaning) when the semantic index exists.
    Each is optional; whatever is available gets fused, so the function degrades
    without branching into separate code paths.

    `exact=True` uses BM25 alone. RRF fuses by RANK, which discards how far
    ahead a hit was: a near-verbatim match scoring 30.8 against 11.2 lands one
    rank above a mediocre block and can then be outvoted by the other rankings.
    That is the right trade for a QUESTION and the wrong one for verifying a
    QUOTE you already have, so the two modes are kept separate and explicit —
    a threshold that silently flipped between them would be worse than either."""
    root = Path(root)
    blocks, tokens = _load_blocks(root)
    if not blocks:
        return []

    # --video restricts the CANDIDATES, not the statistics: BM25 keeps its IDF
    # over the whole corpus (a term is rare relative to the channel, not to one
    # video) and the semantic vectors keep their original positions.
    allowed: set[int] | None = None
    if video:
        needle = video.lower()
        allowed = {i for i, b in enumerate(blocks) if needle in b["video"].lower()}
        if not allowed:
            return []

    def _keep(ranking):
        return [i for i in ranking if allowed is None or i in allowed]

    engine = BM25(tokens)
    q_tokens = _tokenize(question)
    depth = 50 if allowed is None else len(blocks)
    bm25_hits = [h for h in engine.search(q_tokens, k=depth)
                 if allowed is None or h[0] in allowed]
    rankings = [[i for i, _ in bm25_hits][:50]]
    method = "bm25"

    title_ranking = _keep(_title_ranking(blocks, q_tokens, engine.idf))
    if title_ranking and not exact:
        rankings.append(title_ranking[:50])
        method = "bm25+title"

    vectors = None if exact else _load_semantic(root, blocks)
    if vectors is not None:
        import numpy as np
        q_vector = np.array(list(_get_embedder().embed([question]))[0],
                            dtype=np.float32)
        q_vector /= np.linalg.norm(q_vector) + 1e-9
        cosines = vectors @ q_vector
        semantic_ranking = _keep([int(i) for i in np.argsort(-cosines)
                                  if cosines[i] >= floor])
        if semantic_ranking:
            rankings.append(semantic_ranking[:50])
            method = "hybrid"

    if len(rankings) > 1:
        fused = _rrf(rankings)
        hits = sorted(fused.items(), key=lambda x: x[1], reverse=True)[:k]
    else:
        hits = bm25_hits[:k]

    # Tell the caller when --exact would have shown something this ranking hid.
    #
    # Score-aware fusion was tried first and measured: no weighting recovers a
    # buried verbatim match without breaking paraphrase queries, because a high
    # BM25 score means "these exact words are dense here" — decisive for a quote,
    # misleading for a paraphrase. The data cannot tell those apart; only the
    # asker's INTENT can, and that is not in the query.
    #
    # So the modes stay separate and the RESULTS are never silently switched.
    # This only ever adds a note, which is why a threshold is acceptable here
    # and was not acceptable as a way to pick the ranking.
    if notes is not None and not exact and len(rankings) > 1 and len(bm25_hits) > 1:
        (best_i, best_s), (_, second_s) = bm25_hits[0], bm25_hits[1]
        shown = {i for i, _ in hits}
        if second_s > 0 and best_s >= 2 * second_s and best_i not in shown:
            b = blocks[best_i]
            notes.append(
                f"A near-verbatim keyword match was outranked by meaning: "
                f"{b['video']} [{b['time']}]. Rerun with --exact to see it.")

    results = []
    for i, score in hits:
        b = blocks[i]
        snippet = re.sub(r"\s+", " ", b["text"])[:280]
        results.append({
            "video": b["video"], "time": b["time"],
            "link": _link_at_time(b["url"], b["time"]),
            "score": round(float(score), 4), "method": method,
            "snippet": snippet,
        })
    return results


def main(argv: list[str] | None = None) -> int:
    # argparse, NOT hand-rolled sys.argv parsing. The old code read argv[1],
    # argv[2] and scanned for "--k", so any other flag was silently ignored:
    # `--video Hardmax` searched the whole corpus and returned another video,
    # with no error. argparse rejects unknown arguments, which closes that
    # failure mode for every flag added from now on.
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
    parser.add_argument("--floor", type=float, default=_SEMANTIC_FLOOR,
                        metavar="COS",
                        help=f"minimum cosine for a semantic hit "
                             f"(default: {_SEMANTIC_FLOOR}; lower = more recall, "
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
