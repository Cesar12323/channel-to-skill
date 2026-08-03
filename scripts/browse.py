"""Atom: navigate a mind's CATALOGUE (what is in here?).

Distinct responsibility from search.py, which answers "where was this said?".
This one answers "what does this corpus contain?" — the question you ask before
you know what to search for.

The fetch already produces index.json (186 chapters -> video + timestamp),
classes.json (format x topic taxonomy) and meta.json (the manifest), but until
now nothing could read them: they were rich files with no reader, so using them
meant hand-writing JSON parsing every time.

Usage:
  python browse.py <mind-dir> --videos            list every video
  python browse.py <mind-dir> --topics            the topic/format taxonomy
  python browse.py <mind-dir> --chapters "nose"   chapters matching a term
  python browse.py <mind-dir> --stats             corpus manifest
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import console  # noqa: E402
console.setup()


def _load(root: Path, name: str) -> dict:
    """Missing artefacts are normal on an old or partial mind: say which file is
    absent and how to rebuild it, instead of raising a traceback at the user."""
    path = root / name
    if not path.exists():
        raise SystemExit(
            f"{name} not found in {root}.\n"
            f"  Rerun the fetch to regenerate it: "
            f"python scripts/channel_fetch.py <url> --out <dir>")
    try:
        return json.loads(path.read_text(encoding="utf-8", errors="replace"))
    except json.JSONDecodeError as error:
        raise SystemExit(f"{name} is not valid JSON: {error}")


def videos(root: Path) -> int:
    meta = _load(root, "meta.json")
    rows = meta.get("videos", [])
    print(f"{meta.get('channel', '?')} — {len(rows)} videos\n")
    for v in rows:
        words = v.get("word_count", 0)
        flag = "" if v.get("transcript_source") != "none" else "  [NO TRANSCRIPT]"
        print(f"  [{v.get('date') or '????-??-??'}] {v.get('title', '?')[:60]}")
        print(f"      {words:>6,} words · {v.get('url', '')}{flag}")
    return 0


def topics(root: Path) -> int:
    data = _load(root, "classes.json")
    print(f"{data.get('channel', '?')} — {data.get('video_count', 0)} videos\n")
    print("BY FORMAT")
    for name, count in sorted(data.get("by_format", {}).items(),
                              key=lambda kv: -kv[1]):
        print(f"  {count:>3}  {name}")
    print("\nBY TOPIC  (from the MindGraph communities)")
    for name, count in sorted(data.get("by_topic", {}).items(),
                              key=lambda kv: -kv[1]):
        print(f"  {count:>3}  {name}")
    return 0


def chapters(root: Path, needle: str) -> int:
    data = _load(root, "index.json")
    found = [c for c in data.get("chapter_index", [])
             if needle.lower() in (c.get("topic", "") + c.get("video_title", "")).lower()]
    if not found:
        print(f"No chapter matches {needle!r} "
              f"(of {data.get('chapter_count', 0)} indexed).")
        print("  Chapter titles are short: try search.py for the transcript text.")
        return 1
    print(f"{len(found)} chapters matching {needle!r}\n")
    for c in found[:40]:
        mark = " ~" if c.get("synthetic") else ""
        print(f"  [{c.get('time')}]{mark} {c.get('video_title', '')[:52]}")
        print(f"      {c.get('topic', '')[:88]}")
        print(f"      {c.get('link', '')}")
    if len(found) > 40:
        print(f"\n  … and {len(found) - 40} more.")
    return 0


def stats(root: Path) -> int:
    meta = _load(root, "meta.json")
    total = meta.get("video_count", 0)
    done = meta.get("transcribed", 0)
    print(f"channel      {meta.get('channel', '?')}")
    print(f"language     {meta.get('channel_language') or '?'}"
          f"   (skill: {meta.get('skill_language') or 'not set'})")
    print(f"videos       {total}   with transcript: {done}"
          f"{'  ← INCOMPLETE' if total and done < total else ''}")
    print(f"words        {meta.get('total_words', 0):,}")
    print(f"ingested     {meta.get('ingested_at', '?')}")
    if meta.get("partial"):
        print("state        PARTIAL — the fetch was interrupted, rerun it")
    for name, label in (("embeddings.npy", "semantic index built"),
                        ("NEW_SINCE.md", "UNDISTILLED delta present")):
        if (root / name).exists():
            print(f"note         {label}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="browse.py", description="Navigate what a mind's corpus contains.")
    parser.add_argument("mind_dir", help="the <channel>-mind directory (usually '.')")
    what = parser.add_mutually_exclusive_group(required=True)
    what.add_argument("--videos", action="store_true", help="list every video")
    what.add_argument("--topics", action="store_true", help="format/topic taxonomy")
    what.add_argument("--chapters", metavar="TEXT", help="chapters matching TEXT")
    what.add_argument("--stats", action="store_true", help="corpus manifest")
    opts = parser.parse_args(argv)

    root = Path(opts.mind_dir)
    if not root.is_dir():
        raise SystemExit(f"Not a directory: {root}")
    if opts.videos:
        return videos(root)
    if opts.topics:
        return topics(root)
    if opts.stats:
        return stats(root)
    return chapters(root, opts.chapters)


if __name__ == "__main__":
    raise SystemExit(main())
