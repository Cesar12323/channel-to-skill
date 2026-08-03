"""Atom: video classifier (class grouper/differentiator).

Complementary to MindGraph (which clusters CONCEPTS): here we cluster VIDEOS
on two independent axes —
  · format : the content type (tutorial, course, comparison, news, business,
             build-along) inferred from title/structure patterns;
  · topic  : what it talks about, assigned to the MindGraph community whose
             concepts appear the most in the transcript.
Produces a navigable taxonomy: classes.json + classes_report.md.
Deterministic, no external dependencies (uses only the frequent_words atom).

Usage: python classify.py <mind-dir>
"""
from __future__ import annotations

import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import console  # noqa: E402
console.setup()
import frequent_words  # noqa: E402
import source_md       # noqa: E402

# FORMAT rules: (label, regex pattern on the title). First ordered match wins,
# from the most specific to the most generic. GENERIC bilingual IT+EN
# patterns: never words specific to a single channel (those emerge from the
# MindGraph, not from here).
_format_rules = [
    ("course", r"\b(course|masterclass|bootcamp|full guide|complete guide|corso( completo)?|lezione|\d+\s*(hours?|ore))\b"),
    ("comparison", r"(\bvs\.?\b|versus|\breview\b|recensione|confronto|comparison|compared|benchmark|\btested\b|i tried|ho (provato|testato)|meglio (di|del))"),
    ("news", r"(breaking|just (dropped|released|announced)|is here|out now|first look|new (model|release|version)|novit[aà]|è (uscito|arrivato)|annunci(o|ato)|aggiornament)"),
    ("opinion", r"(\?$|the truth|unpopular|hot take|why (you|i)|stop |you'?re doing .* wrong|\bis .* dead\b|la verit[aà]|perch[eé] (non|nessuno)|opinione|il mio parere|la mia esperienza|smettila|errori? (che|da))"),
    ("build-along", r"(i built|i made|let'?s build|live build|from scratch|\btemplate\b|ho (creato|costruito|fatto)|costruiamo|creiamo|progetto (completo|reale))"),
    ("business", r"([$€]|\bagency\b|agenzia|\bclienti?\b|\bclient\b|pricing|prezz|make money|guadagn|\bsoldi\b|\bsell(ing)?\b|vendere|\bbusiness\b|freelance|\bincome\b)"),
    ("tutorial", r"(how to|step[- ]by[- ]step|\bguide\b|guida|tutorial|explained|spiegat|\bcome\b|impar|\blearn\b|beginner|principiant|\btips?\b|tricks?|trucchi|consigli|migliori|\bbest\b|ways? to|set ?up|\bmaster\b|hacks?)"),
]


def _format_of(title: str) -> str:
    t = title.lower().strip()
    for label, pattern in _format_rules:
        if re.search(pattern, t):
            return label
    return "other"


def _topic_from_graph(text: str, communities: list[dict]) -> tuple[str, int]:
    """Assigns topic = the MindGraph community best represented in the video.
    The score is normalized by community size (√size) so the largest community
    does not always win. At least 2 concepts must be present.

    TOKEN match (not substring) for single-word concepts: "art" must not fire
    inside "start". Phrases (bigrams) stay substring."""
    tokens = set(frequent_words._tokenize(text))
    lower = text.lower()

    def _present(concept: str) -> bool:
        if " " in concept:
            return concept in lower
        return concept in tokens

    best, best_norm, best_hits = "misc", 0.0, 0
    for c in communities:
        hits = sum(1 for concept in c["members"] if _present(concept))
        if hits < 2:
            continue
        norm = hits / (max(len(c["members"]), 1) ** 0.5)
        if norm > best_norm:
            best, best_norm, best_hits = c["label"], norm, hits
    return best, best_hits


def classify_videos(root: str | Path) -> dict:
    root = Path(root)
    meta = json.loads((root / "meta.json").read_text(encoding="utf-8"))
    graph_path = root / "graph.json"
    communities = []
    if graph_path.exists():
        communities = json.loads(graph_path.read_text(encoding="utf-8")).get("communities", [])

    classified = []
    by_format = Counter()
    by_topic = Counter()
    topic_index: dict[str, list[str]] = defaultdict(list)

    for v in meta.get("videos", []):
        fmt = _format_of(v["title"])
        topic, strength = "misc", 0
        source = root / Path(v["file"])
        if communities and source.exists():
            body = source_md.transcript_body(
                source.read_text(encoding="utf-8", errors="replace"))
            topic, strength = _topic_from_graph(body, communities)
        classified.append({
            "n": v["n"], "title": v["title"], "url": v["url"],
            "format": fmt, "topic": topic, "topic_strength": strength,
        })
        by_format[fmt] += 1
        by_topic[topic] += 1
        topic_index[topic].append(v["title"])

    result = {
        "channel": meta.get("channel"),
        "video_count": len(classified),
        "by_format": dict(by_format.most_common()),
        "by_topic": dict(by_topic.most_common()),
        "videos": classified,
    }
    (root / "classes.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    _write_report(root, result)
    return result


def _write_report(root: Path, r: dict) -> None:
    lines = [f"# Classes — {r['channel']}", ""]
    lines.append(f"> {r['video_count']} videos classified on two axes: **format** "
                 f"(content type) and **topic** (MindGraph community).\n")
    lines.append("## By format\n")
    lines.append("| format | videos |")
    lines.append("|--------|-------:|")
    for k, n in r["by_format"].items():
        lines.append(f"| {k} | {n} |")
    lines.append("\n## By topic\n")
    lines.append("| topic | videos |")
    lines.append("|-------|-------:|")
    for k, n in r["by_topic"].items():
        lines.append(f"| {k} | {n} |")
    lines.append("\n> Per-video detail in `classes.json`. Use this taxonomy "
                 "to route questions to the right class.")
    (root / "classes_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python classify.py <mind-dir>")
        raise SystemExit(2)
    res = classify_videos(sys.argv[1])
    print(f"Classes: {res['video_count']} videos · formats {list(res['by_format'])} · "
          f"{len(res['by_topic'])} topics")
