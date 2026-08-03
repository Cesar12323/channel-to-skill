"""Atom: corpus -> MindGraph (the channel's knowledge graph).

Co-occurrence graph: concepts are the domain lexicon, edges are co-occurrence
across videos, communities are the macro-topics. Edges are PMI-weighted and
IDF-filtered so real clusters emerge. Communities via label propagation, in
pure Python (no external dependencies).

Output in the skill root:
  graph.json         nodes + edges + communities (for queries/programs)
  graph_report.md    readable audit: god nodes + communities + key videos
  graph.html         visual viewer (vis-network via CDN, data embedded)

Usage: python build_graph.py <mind-dir>
"""
from __future__ import annotations

import json
import math
import random
import sys
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import console  # noqa: E402
console.setup()
import frequent_words  # noqa: E402
import source_md       # noqa: E402


def _concepts(documents: list[str], n_words: int = 160, n_phrases: int = 120):
    """Concept vocabulary = the corpus's DISTINCTIVE terms.

    Uses TF-IDF ACROSS videos (the same atom that produces KNOWS/signals.md),
    not raw frequency over the concatenated text. Raw frequency ranks whatever
    the creator says most — "same", "real", "already", "whatever" — which then
    dominate the god nodes and dilute every community. TF-IDF demotes terms
    present in nearly every video, which is exactly what a domain vocabulary
    needs, and it is language-agnostic: no stopword list to maintain."""
    words, phrases = frequent_words.tfidf_signals(documents, n_words, n_phrases)
    if not words:
        # Corpus too small for TF-IDF: below ~4 videos its df>1 filter and its
        # 0.60 ceiling exclude each other and everything is discarded. Fall back
        # to raw frequency, exactly as signals_markdown does, so a 2-3 video
        # playlist still gets a graph instead of an empty one.
        joined = "\n".join(documents)
        words = frequent_words.top_words(joined, n_words)
        phrases = frequent_words.top_phrases(joined, n_phrases)
    return [w for w, _ in words if len(w) > 3], [p for p, _ in phrases]


def _present_concepts(text: str, words: list[str], phrases: list[str],
                      min_tf: int = 2) -> set[str]:
    """Concepts present in a single video.

    A concept counts as present only when it occurs at least `min_tf` times.
    Said once, a term is almost always outro boilerplate ("notification button",
    "daily uploads", "music") rather than a topic of that video — and boilerplate
    co-occurs perfectly with itself across the channel, so it used to produce the
    strongest fake communities in the graph. Language-agnostic: it filters by
    repetition, not by a word list."""
    counts = Counter(frequent_words._tokenize(text))
    lower = text.lower()
    found = {w for w in words if counts[w] >= min_tf}
    found |= {p for p in phrases if lower.count(p) >= min_tf}
    return found


def _dedupe_variants(vocabulary: list[str], df: Counter) -> list[str]:
    """Collapses singular/plural twins ("dating app" / "dating apps").

    They are one concept, and since they co-occur almost perfectly they scored
    the highest PMI in the graph — filling the communities with pairs that say
    nothing. Keeps the more frequent form, preserving vocabulary order."""
    kept: dict[str, str] = {}
    for c in vocabulary:
        key = " ".join(w[:-1] if len(w) > 3 and w.endswith("s") else w
                       for w in c.split())
        best = kept.get(key)
        if best is None or df[c] > df[best]:
            kept[key] = c
    survivors = set(kept.values())
    return [c for c in vocabulary if c in survivors]


def _label_propagation(neighbors: dict[str, dict[str, float]], rounds: int = 30) -> dict[str, str]:
    """Community detection: each node takes the weighted label of its neighbors."""
    labels = {n: n for n in neighbors}
    nodes = list(neighbors)
    rng = random.Random(42)
    for _ in range(rounds):
        rng.shuffle(nodes)
        changed = False
        for n in nodes:
            if not neighbors[n]:
                continue
            votes: dict[str, float] = defaultdict(float)
            for m, weight in neighbors[n].items():
                votes[labels[m]] += weight
            best = max(votes, key=votes.get)
            if labels[n] != best:
                labels[n] = best
                changed = True
        if not changed:
            break
    return labels


def build(root: str | Path, min_edge: int | None = None, max_edges: int = 400,
          min_pmi: float = 1.0) -> dict:
    root = Path(root)
    meta = json.loads((root / "meta.json").read_text(encoding="utf-8"))
    videos = [v for v in meta.get("videos", []) if v.get("transcript_source") != "none"]

    # 1) read corpus and build the concept vocabulary
    texts: list[tuple[dict, str]] = []
    pieces: list[str] = []
    for v in videos:
        p = root / Path(v["file"])
        if not p.exists():
            continue
        body = source_md.transcript_body(p.read_text(encoding="utf-8", errors="replace"))
        texts.append((v, body))
        pieces.append(body)
    words, phrases = _concepts(pieces, n_words=160, n_phrases=120)
    n_doc = max(len(texts), 1)

    # ADAPTIVE THRESHOLD. min_edge used to be a fixed 5, tuned on 200-300 video
    # corpora. On a small channel that is an absolute wall: 5 videos out of 28 is
    # 18% of the corpus, so virtually no pair clears it and the graph collapses to
    # a handful of trivial twins. Scale it with the corpus, but never above the
    # historical 5 — graphs already built on large channels stay identical.
    if min_edge is None:
        min_edge = max(2, min(5, round(0.08 * n_doc)))

    # 2a) document frequency per concept (how many videos it appears in)
    present_per_video: list[set[str]] = []
    df = Counter()
    for _v, body in texts:
        present = _present_concepts(body, words, phrases)
        present_per_video.append(present)
        for c in present:
            df[c] += 1

    # 2b) IDF filter: discard UBIQUITOUS concepts (>45% of videos = filler, no
    #     signal) and overly rare ones (<2 videos). Distinctive terms remain.
    ceiling = 0.45 * n_doc
    vocabulary = [c for c in (words + phrases) if 2 <= df[c] <= ceiling]
    vocabulary = _dedupe_variants(vocabulary, df)
    vocab_set = set(vocabulary)

    # 2c) co-occurrence (edges) over the distinctive concepts only
    degree = Counter()
    edge_weight: dict[tuple[str, str], int] = defaultdict(int)
    videos_per_concept: dict[str, list[dict]] = defaultdict(list)
    for (v, _body), present in zip(texts, present_per_video):
        present = present & vocab_set
        for c in present:
            degree[c] += 1
            videos_per_concept[c].append(v)
        for a, b in combinations(sorted(present), 2):
            edge_weight[(a, b)] += 1

    # 3) weight edges with PMI (association beyond chance): drops the ties of
    #    ubiquitous concepts, keeps DISTINCTIVE ones → clusters emerge.
    scored = []
    for (a, b), cooc in edge_weight.items():
        if cooc < min_edge:
            continue
        pa, pb, pab = degree[a] / n_doc, degree[b] / n_doc, cooc / n_doc
        if pa <= 0 or pb <= 0:
            continue
        pmi = math.log(pab / (pa * pb))
        if pmi > min_pmi:
            scored.append((a, b, cooc, pmi))
    scored.sort(key=lambda e: e[3], reverse=True)   # by PMI
    scored = scored[:max_edges]
    edges = [(a, b, w) for a, b, w, _ in scored]         # displayed weight = co-occurrence
    neighbors: dict[str, dict[str, float]] = defaultdict(dict)
    for a, b, _, pmi in scored:                          # community weighted on PMI
        neighbors[a][b] = pmi
        neighbors[b][a] = pmi
    for c in vocabulary:
        neighbors.setdefault(c, {})

    # 4) communities (PMI) + centrality = number of videos the concept appears in
    labels = _label_propagation(neighbors)
    centrality = {c: degree.get(c, 0) for c in vocabulary}

    # relabel communities with their most central concept (the cluster's god node)
    community_members: dict[str, list[str]] = defaultdict(list)
    for n, lb in labels.items():
        community_members[lb].append(n)
    communities = []
    # `vocabulary` is already ordered by TF-IDF, so a concept's position in it is
    # its distinctiveness rank.
    rank = {c: i for i, c in enumerate(vocabulary)}
    for lb, members in community_members.items():
        if len(members) < 2:
            continue
        members.sort(key=lambda m: centrality[m], reverse=True)
        # Label with the most DISTINCTIVE member, not the most central one.
        # Centrality picks whatever is said in the most videos, which is how
        # communities ended up called "many", "area" and "crazy" while holding
        # rhinoplasty / limb lengthening / double jaw.
        head = min(members, key=lambda m: rank.get(m, len(rank)))
        video_hits = Counter()
        for m in members:
            for v in videos_per_concept.get(m, []):
                video_hits[v["title"]] += 1
        communities.append({
            "id": head,
            "label": head,
            "size": len(members),
            "members": members,
            "top_videos": [t for t, _ in video_hits.most_common(5)],
        })
    communities.sort(key=lambda c: c["size"], reverse=True)

    god_nodes = sorted(vocabulary, key=lambda c: centrality.get(c, 0), reverse=True)[:15]

    graph = {
        "channel": meta.get("channel"),
        "node_count": len([c for c in vocabulary if centrality.get(c, 0) > 0]),
        "edge_count": len(edges),
        "community_count": len(communities),
        "params": {"videos": n_doc, "min_edge": min_edge, "min_pmi": min_pmi},
        "god_nodes": [{"concept": g, "centrality": round(centrality.get(g, 0), 1),
                       "videos": degree.get(g, 0)} for g in god_nodes],
        "communities": communities,
        "nodes": [{"id": c, "degree": round(centrality.get(c, 0), 1),
                   "videos": degree.get(c, 0), "community": labels.get(c, c)}
                  for c in vocabulary if centrality.get(c, 0) > 0],
        "edges": [{"source": a, "target": b, "weight": w} for a, b, w in edges],
    }
    (root / "graph.json").write_text(
        json.dumps(graph, ensure_ascii=False, indent=2), encoding="utf-8")
    _write_report(root, graph)
    _write_html(root, graph)
    return graph


def _write_report(root: Path, g: dict) -> None:
    lines = [f"# MindGraph — {g['channel']}", ""]
    lines.append(f"> The channel's knowledge graph: **{g['node_count']} concepts**, "
                 f"**{g['edge_count']} ties**, **{g['community_count']} topic communities**.")
    lines.append("> Concept co-occurrence across videos. God nodes = most central concepts.\n")
    p = g.get("params", {})
    lines.append(f"> Built on {p.get('videos', '?')} videos with "
                 f"`min_edge={p.get('min_edge', '?')}`, `min_pmi={p.get('min_pmi', '?')}`.\n")
    # HONESTY GATE: on a thin corpus the communities can still be noise. Say so
    # here, because SKILL.md sends the agent to this file as the scaffold for
    # KNOWS/domain.md — a silent bad scaffold is worse than no scaffold.
    if g["edge_count"] < 10 or g["community_count"] < 3:
        lines.append(
            "> ⚠️ **Thin graph — do not use it as the scaffold for `KNOWS/domain.md`.**\n"
            "> Too few ties emerged to trust these communities (typical below ~60-80\n"
            "> videos, or on a channel with very heterogeneous topics). Build the topic\n"
            "> map from `KNOWS/signals.md` and from the sources instead.\n")
    lines.append("## God nodes (central concepts)\n")
    lines.append("| concept | centrality | in N videos |")
    lines.append("|---------|-----------:|------------:|")
    for gn in g["god_nodes"]:
        lines.append(f"| {gn['concept']} | {gn['centrality']} | {gn['videos']} |")
    lines.append("\n## Topic communities\n")
    for i, c in enumerate(g["communities"][:12], 1):
        lines.append(f"### {i}. {c['label']}  ({c['size']} concepts)")
        lines.append("- **Concepts:** " + ", ".join(c["members"][:14]))
        if c["top_videos"]:
            lines.append("- **Key videos:** " + " · ".join(c["top_videos"][:4]))
        lines.append("")
    (root / "graph_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_html(root: Path, g: dict) -> None:
    data = json.dumps({
        "nodes": [{"id": n["id"], "label": n["id"], "value": n["degree"],
                   "group": n["community"]} for n in g["nodes"]],
        "edges": [{"from": e["source"], "to": e["target"], "value": e["weight"]}
                  for e in g["edges"]],
    }, ensure_ascii=False)
    page = """<!doctype html><html><head><meta charset="utf-8">
<title>MindGraph — %s</title>
<script src="https://unpkg.com/vis-network/standalone/umd/vis-network.min.js"></script>
<style>html,body{margin:0;height:100%%;background:#0f1117;color:#ddd;font-family:sans-serif}
#h{padding:8px 14px;font-size:14px}#g{height:calc(100%% - 40px)}</style></head>
<body><div id="h">MindGraph — <b>%s</b> · %d concepts · %d communities
(offline: open graph.json)</div><div id="g"></div>
<script>const D=%s;const c=document.getElementById('g');
new vis.Network(c,{nodes:new vis.DataSet(D.nodes),edges:new vis.DataSet(D.edges)},
{nodes:{shape:'dot',scaling:{min:5,max:40},font:{color:'#ddd'}},
edges:{color:{opacity:0.3},smooth:false},physics:{stabilization:true,
barnesHut:{gravitationalConstant:-8000,springLength:120}}});</script>
</body></html>""" % (g["channel"], g["channel"], g["node_count"],
                     g["community_count"], data)
    (root / "graph.html").write_text(page, encoding="utf-8")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python build_graph.py <mind-dir>")
        raise SystemExit(2)
    gr = build(sys.argv[1])
    print(f"MindGraph: {gr['node_count']} concepts · {gr['edge_count']} ties · "
          f"{gr['community_count']} communities → graph.json / graph_report.md / graph.html")
