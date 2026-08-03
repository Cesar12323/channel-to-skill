"""Atom: video descriptions -> pre-populated links.md (deterministic).

Single responsibility: extract URLs from the description section of the
sources, de-duplicate, count how many videos each link appears in and split
boilerplate (links present almost everywhere: socials, fixed sponsors,
affiliations) from the point resources cited in a few videos — same logic as
the IDF filter: what is everywhere is not signal. Context annotation is the
agent's job: extraction only here.

Usage: python extract_links.py <mind-dir>
"""
from __future__ import annotations

import json
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import console  # noqa: E402
console.setup()
import source_md  # noqa: E402

_re_url = re.compile(r"https?://[^\s<>\)\]\"']+")
_boilerplate_share = 0.40   # link in >40% of videos = recurring, not a resource
_max_resources = 120        # cap: long descriptions generate hundreds of URLs

# Scaffold markers: new English one plus the legacy Italian one, so minds
# distilled before the rename are still recognized as "already annotated".
_todo_markers = ("TODO (agent)", "TODO (agente)")


def _strip_trailing(url: str) -> str:
    return url.rstrip(".,;:!?)»”’’*_")


def extract(root: str | Path) -> dict:
    """Returns {resources: [(url, n_videos)], recurring: [...], example: {url: title}}."""
    root = Path(root)
    meta = json.loads((root / "meta.json").read_text(encoding="utf-8"))
    videos = meta.get("videos", [])
    n = max(len(videos), 1)
    counts: Counter = Counter()
    example: dict[str, str] = {}
    for v in videos:
        p = root / Path(v["file"])
        if not p.exists():
            continue
        text = source_md.description_body(p.read_text(encoding="utf-8", errors="replace"))
        present = {_strip_trailing(u) for u in _re_url.findall(text)}
        for u in present:
            if not u:
                continue
            counts[u] += 1
            example.setdefault(u, v["title"])
    resources = [(u, c) for u, c in counts.most_common() if c / n <= _boilerplate_share]
    recurring = [(u, c) for u, c in counts.most_common() if c / n > _boilerplate_share]
    return {"resources": resources[:_max_resources], "recurring": recurring,
            "example": example, "n_videos": n}


def links_markdown(root: str | Path) -> str:
    data = extract(root)
    lines = ["# Links & resources", ""]
    lines.append("> Extracted automatically from the video descriptions.")
    lines.append("> TODO (agent): annotate the context of the relevant resources"
                 " (what it is, why the creator cites it) and prune the useless ones.")
    lines.append("")
    if data["resources"]:
        lines.append("## Cited resources")
        lines.append("")
        for u, c in data["resources"]:
            where = data["example"].get(u, "")
            lines.append(f"- {u} — in {c} videos (e.g. *{where[:60]}*)")
        lines.append("")
    if data["recurring"]:
        lines.append("## Recurring (boilerplate: socials, sponsors, affiliations)")
        lines.append("")
        for u, c in data["recurring"]:
            lines.append(f"- {u} — in {c}/{data['n_videos']} videos")
        lines.append("")
    if not data["resources"] and not data["recurring"]:
        lines.append("_(no links found in the descriptions)_")
        lines.append("")
    return "\n".join(lines)


def write_links(root: str | Path) -> bool:
    """Writes links.md ONLY if absent or still scaffold (undistilled TODO):
    a links.md already annotated by the agent is never touched."""
    root = Path(root)
    path = root / "links.md"
    if path.exists():
        text = path.read_text(encoding="utf-8", errors="replace")
        if not any(m in text for m in _todo_markers):
            return False
    path.write_text(links_markdown(root), encoding="utf-8")
    return True


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python extract_links.py <mind-dir>")
        raise SystemExit(2)
    if write_links(sys.argv[1]):
        print("links.md pre-populated from the descriptions")
    else:
        print("links.md already distilled: not touched")
