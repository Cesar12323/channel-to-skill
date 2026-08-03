"""Molecule: orchestrates the atoms into the skeleton of a MIND skill.

Channel URL -> sources/*.md (one per video) + meta.json + KNOWS/signals.md +
index.json + MindGraph + MIND scaffold with TODO markers. The semantic
distillation (domain, models, patterns, voice, MIND.md) is done by the AGENT
afterwards, as per SKILL.md — this script does deterministic I/O only.

Usage:
  python channel_fetch.py <channel_url> [--out DIR] [--name SLUG]
      [--max N] [--langs it.*,en.*] [--whisper small|base|none]
      [--keep-audio] [--check]
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import console          # noqa: E402
console.setup()
import srt_clean          # noqa: E402
import frequent_words     # noqa: E402
import transcribe as tr   # noqa: E402
import ytdlp_utils as yt  # noqa: E402
import build_index        # noqa: E402
import build_graph        # noqa: E402
import classify           # noqa: E402
import extract_links      # noqa: E402
import search             # noqa: E402
import source_md          # noqa: E402


def slugify(text: str) -> str:
    text = re.sub(r"[^\w\s-]", "", (text or "").lower()).strip()
    return re.sub(r"[\s_-]+", "-", text)[:60] or "channel"


def _frontmatter_value(md: str, key: str) -> str:
    """Reads a value from the YAML frontmatter of an already-written source."""
    found = re.search(rf"^{re.escape(key)}:\s*(.+)$", md, re.MULTILINE)
    return found.group(1).strip() if found else ""


def _extract_transcript(md: str) -> str:
    """Recovers the transcript text (for the corpus) from an existing file,
    stripping the [mm:ss] markers. Legacy Italian headings are handled by
    source_md."""
    body = source_md.transcript_body(md)
    if body.startswith("_("):           # "no transcript" placeholder
        return ""
    return re.sub(r"\*\*\[\d{1,2}:\d{2}\]\*\*", "", body).strip()


def _fmt_duration(seconds) -> str:
    if not seconds:
        return "?"
    seconds = int(seconds)
    hours, minutes = divmod(seconds // 60, 60)
    return f"{hours}h{minutes:02d}m" if hours else f"{minutes}m"


def _manifest_entry(n: int, v: dict, file_name: str, source: str, plain: str,
                    language: str, info: dict | None = None) -> dict:
    """One row of the video manifest (shared by resume and fresh fetch)."""
    info = info or {}
    return {
        "n": n, "id": v["id"], "title": v["title"], "url": v["url"],
        "date": info.get("upload_date") or v.get("upload_date"),
        "duration": info.get("duration") or v.get("duration"),
        "language": language, "transcript_source": source,
        "word_count": len(plain.split()), "file": f"sources/{file_name}",
    }


def _step(label: str, action) -> None:
    """Non-fatal post-fetch step: if it fails, the run continues."""
    try:
        action()
    except Exception as error:
        print(f"  {label} skipped: {error}")


def build_video_markdown(info: dict, transcript_md: str, source: str) -> str:
    title = info.get("title", info.get("id"))
    url = info.get("webpage_url") or f"https://youtu.be/{info.get('id')}"
    date = info.get("upload_date", "")
    if date and len(date) == 8:
        date = f"{date[:4]}-{date[4:6]}-{date[6:]}"
    chapters = info.get("chapters") or []
    description = (info.get("description") or "").strip()

    out = [
        "---",
        f'title: "{title}"',
        f"id: {info.get('id')}",
        f"url: {url}",
        f"date: {date}",
        f"duration: {_fmt_duration(info.get('duration'))}",
        f"language: {info.get('language') or ''}",
        f"transcript_source: {source}",
        "---",
        f"\n# {title}\n",
        f"- **URL:** {url}",
        f"- **Date:** {date}  ·  **Duration:** {_fmt_duration(info.get('duration'))}",
        f"- **Transcript:** {source}\n",
    ]
    if chapters:
        out.append("## Chapters")
        for ch in chapters:
            start = int(ch.get("start_time", 0))
            mm, ss = divmod(start, 60)
            out.append(f"- [{mm:02d}:{ss:02d}] {ch.get('title','')}")
        out.append("")
    if description:
        out.append("## Description\n")
        out.append(description + "\n")
    # Comments go BEFORE the transcript: the whole pipeline extracts the
    # corpus via source_md.transcript_body, so comments never pollute the
    # graph, signals or search. They feed the distillation of SAYS/faq.md.
    comments = info.get("comments") or []
    if comments:
        out.append("## Comments (top)\n")
        for c in comments[:60]:
            c_text = re.sub(r"\s+", " ", (c.get("text") or "")).strip()
            if not c_text:
                continue
            author = c.get("author") or "?"
            mark = " **[CREATOR]**" if c.get("author_is_uploader") else ""
            prefix = "- " if c.get("parent") in (None, "root") else "  - ↳ "
            out.append(f"{prefix}**{author}**{mark}: {c_text[:400]}")
        out.append("")
    # The HTML-comment marker is the collision-proof delimiter every parser
    # keys on (source_md.TRANSCRIPT_MARKER); the heading is for humans.
    out.append("## Transcript")
    out.append(source_md.TRANSCRIPT_MARKER + "\n")
    out.append(transcript_md or "_(no transcript available)_")
    return "\n".join(out) + "\n"


def _write_meta(root: Path, channel: dict, urls: list[str], name: str,
                manifest: list[dict], partial: bool,
                skill_language: str | None = None) -> dict:
    """Composes and writes meta.json. Also called mid-run (partial=True) so a
    crash never leaves the skill without a manifest."""
    lang_counts = Counter(
        (m.get("language") or "").split("-")[0] for m in manifest if m.get("language"))
    channel_language = lang_counts.most_common(1)[0][0] if lang_counts else ""
    meta = {
        "channel": channel.get("title") or channel.get("uploader") or name,
        "channel_url": urls[0],          # compat: index/search read this
        "channel_urls": urls,
        "channel_id": channel.get("id"),
        "channel_language": channel_language,
        "description": channel.get("description", ""),
        "video_count": len(manifest),
        "transcribed": sum(1 for m in manifest if m["transcript_source"] != "none"),
        "total_words": sum(m["word_count"] for m in manifest),
        "ingested_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "videos": manifest,
    }
    if skill_language:
        meta["skill_language"] = skill_language
    if partial:
        meta["partial"] = True
    (root / "meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return meta


def _write_delta(root: Path, manifest: list[dict], previous_ids: set[str]) -> None:
    """NEW_SINCE.md: the videos new since the last distillation. MERGES with a
    delta still on disk (two consecutive fetches do not lose the first batch);
    the agent deletes the file once it has distilled."""
    if not previous_ids:
        return                                   # first run: everything gets distilled
    path = root / "NEW_SINCE.md"
    existing_lines: list[str] = []
    if path.exists():
        existing_lines = [l for l in path.read_text(
            encoding="utf-8", errors="replace").splitlines() if l.startswith("- ")]
    new = [m for m in manifest if m["id"] not in previous_ids]
    new_lines = [
        f"- [{m.get('date') or '?'}] **{m['title']}** — `{m['file']}`"
        f" ({m['word_count']} words)"
        for m in new
        if not any(m["file"] in l for l in existing_lines)
    ]
    entries = existing_lines + new_lines
    if not entries:
        return
    path.write_text("\n".join([
        f"# New videos since the last distillation ({len(entries)})",
        "",
        "> Distill ONLY these sources and merge them into the existing MIND",
        "> files (KNOWS/DOES/THINKS/SAYS/CHEATSHEET), then DELETE this file.",
        "",
        *entries,
    ]) + "\n", encoding="utf-8")
    print(f"  NEW_SINCE.md: {len(entries)} videos to distill (delta)")


_scaffold = {
    "MIND.md": "# {name} — MIND (agent)\n\n> TODO (agent): assemble here the system prompt that makes Claude reason\n> and answer LIKE this channel, using KNOWS/ THINKS/ SAYS.\n",
    "KNOWS/domain.md": "# Domain\n\n> TODO (agent): what the channel is about, topic map, sub-topics.\n",
    "KNOWS/lexicon.md": "# Lexicon\n\n> TODO (agent): key terms defined in the creator's own sense.\n",
    "KNOWS/models.md": "# Models (vision + named methods)\n\n> TODO (agent): frameworks and mental models, with the creator's exact names.\n",
    "DOES/abilities.md": "# Abilities (SKILLS)\n\n> TODO (agent): what they can DO, 1 section per competence, step-by-step.\n",
    "DOES/playbooks.md": "# Playbooks\n\n> TODO (agent): recurring complete end-to-end procedures.\n",
    "THINKS/moves.md": "# Moves (PATTERNS)\n\n> TODO (agent): what they always do/recommend. Cite video+timestamp.\n",
    "THINKS/traps.md": "# Traps (ANTI-PATTERNS)\n\n> TODO (agent): what they avoid and why. Cite the source.\n",
    "THINKS/rules.md": "# Rules (heuristics)\n\n> TODO (agent): practical rules of thumb.\n",
    "THINKS/stances.md": "# Stances (opinions)\n\n> TODO (agent): strong positions and takes.\n",
    "SAYS/voice.md": "# Voice\n\n> TODO (agent): tone, rhythm, signature phrases. Feeds MIND.md.\n",
    "SAYS/quotes.md": "# Quotes\n\n> TODO (agent): memorable literal quotes with video+timestamp.\n",
    "SAYS/faq.md": "# FAQ\n\n> TODO (agent): recurring questions + answer the creator's way.\n",
    "CHEATSHEET.md": "# Cheatsheet\n\n> TODO (agent): actionable 1-page digest — frameworks, rules, do/don't. The scannable synthesis of the whole MIND.\n",
    "links.md": "# Links & resources\n\n> TODO (agent): public links cited in the descriptions.\n",
}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("channel_urls", nargs="*",
                        help="one or more sources: channel, playlist, second channel…")
    parser.add_argument("--out", default=str(Path.home() / ".claude" / "skills"))
    parser.add_argument("--name", default=None)
    parser.add_argument("--max", type=int, default=None,
                        help="video limit (applied PER source)")
    parser.add_argument("--langs", default="en.*,it.*")
    parser.add_argument("--whisper", default="small", help="small|base|medium|none")
    parser.add_argument("--comments", nargs="?", const=40, type=int, default=None,
                        help="fetch the top N comments per video (default 40 if bare flag)")
    parser.add_argument("--keep-audio", action="store_true")
    parser.add_argument("--check", action="store_true")
    opts = parser.parse_args()

    if opts.check:
        print("yt-dlp:", "ok" if _importable("yt_dlp") else "MISSING (auto-install on run)")
        print("faster-whisper:", "ok" if tr.available() else "MISSING")
        print("ffmpeg:", "ok" if shutil.which("ffmpeg") else "MISSING")
        print("fastembed:", "ok" if _importable("fastembed") else "absent (search stays BM25)")
        return 0

    if not opts.channel_urls:
        print("Usage: channel_fetch.py <url...> [--out DIR] [--name SLUG] ...")
        return 2

    yt.ensure_ytdlp()
    use_whisper = opts.whisper.lower() != "none" and tr.available()

    # MULTI-SOURCE: merge the videos of all sources, dedup by ID (a video can
    # live both in the channel and in a playlist). The mind's identity comes
    # from the FIRST source (or from --name).
    channel = yt.channel_info(opts.channel_urls[0])
    videos: list[dict] = []
    seen: set[str] = set()
    for source_url in opts.channel_urls:
        print(f"… reading source: {source_url}")
        for v in yt.list_videos(source_url, limit=opts.max):
            if v["id"] not in seen:
                seen.add(v["id"])
                videos.append(v)
    if not videos:
        print("No videos found. Check the URLs.")
        return 1

    name = slugify(opts.name or channel.get("title") or channel.get("uploader") or "channel")
    root = Path(opts.out) / f"{name}-mind"
    sources_dir = root / "sources"
    audio_dir = root / "_audio"
    sources_dir.mkdir(parents=True, exist_ok=True)

    # meta from the previous run: feeds the DELTA (NEW_SINCE.md) that tells
    # the agent which videos are new since the last distillation.
    previous_meta: dict = {}
    if (root / "meta.json").exists():
        try:
            previous_meta = json.loads(
                (root / "meta.json").read_text(encoding="utf-8"))
        except Exception:
            previous_meta = {}
    previous_ids = {v["id"] for v in previous_meta.get("videos", [])}

    print(f"… {len(videos)} videos → {root}")
    corpus_texts: list[str] = []
    manifest: list[dict] = []

    # RESUME BY ID: the file name is anchored to the video ID (stable), not to
    # the position in the channel. With the old positional names NNN-slug.md
    # every new upload shifted the indexes → duplicates and re-downloads. The
    # id→file map also recognizes legacy files (via frontmatter) and migrates.
    existing: dict[str, Path] = {}
    for p in sources_dir.glob("*.md"):
        if p.stat().st_size > 200:
            with p.open(encoding="utf-8", errors="replace") as f:
                vid = _frontmatter_value(f.read(600), "id")  # id is in the frontmatter
            if vid:
                existing[vid] = p

    for i, v in enumerate(videos, 1):
        file_name = f"{v['id']}-{slugify(v['title'])[:48]}.md"
        target = sources_dir / file_name

        # migration: legacy file (positional name) or changed slug → rename
        old = existing.get(v["id"])
        if old and old.exists() and old != target and not target.exists():
            old.rename(target)

        # RESUME: if the video was already fetched in a previous run, reuse
        # the file on disk instead of hitting YouTube again.
        if target.exists() and target.stat().st_size > 200:
            current = target.read_text(encoding="utf-8", errors="replace")
            source = _frontmatter_value(current, "transcript_source") or "subs"
            plain = _extract_transcript(current)
            if source == "none" and not plain and use_whisper:
                # previous run without transcript (e.g. --whisper none):
                # whisper is available now, retry the fetch from scratch.
                print(f"  [{i}/{len(videos)}] ⟳ no transcript: retrying — {v['title'][:44]}")
                target.unlink()
            else:
                print(f"  [{i}/{len(videos)}] ↺ already present — {v['title'][:48]}")
                if plain and source != "none":
                    corpus_texts.append(plain)
                manifest.append(_manifest_entry(
                    i, v, file_name, source, plain,
                    _frontmatter_value(current, "language")))
                continue

        print(f"  [{i}/{len(videos)}] {v['title'][:60]}")
        fetched = yt.fetch_text(v["url"], audio_dir, video_id=v["id"],
                                langs=opts.langs, comments=opts.comments)
        info = fetched["info"] or v
        transcript_md, plain, source = "", "", "none"

        if fetched["sub_path"]:
            transcript_md = srt_clean.timed_markdown(fetched["sub_path"])
            plain = srt_clean.plain_text(fetched["sub_path"])
            source = fetched["sub_kind"] or "subs"
        elif use_whisper:
            print("      ↳ no subtitles: transcribing with whisper…")
            mp3 = yt.fetch_audio(v["url"], audio_dir, video_id=v["id"])
            if mp3:
                voice = tr.transcribe(mp3, size=opts.whisper)
                transcript_md = tr.timed_markdown(voice["cues"])
                plain = voice["text"]
                source = f"whisper:{opts.whisper}"

        target.write_text(
            build_video_markdown(info, transcript_md, source), encoding="utf-8")
        if plain:
            corpus_texts.append(plain)
        manifest.append(_manifest_entry(
            i, v, file_name, source, plain, info.get("language") or "", info))
        # free THIS video's temp folder (text only: a few KB)
        shutil.rmtree(audio_dir / v["id"], ignore_errors=True)

        # PARTIAL SAVE: if the run dies midway, meta.json still exists (with
        # the partial flag) and index/graph can run on what was fetched.
        if len(manifest) % 20 == 0:
            _write_meta(root, channel, opts.channel_urls, name, manifest,
                        partial=True)

    # per-video temp dirs were removed in the loop: only the dir remains
    if not opts.keep_audio and audio_dir.exists():
        try: audio_dir.rmdir()
        except OSError: pass

    # deterministic FREQUENT WORDS (per-video TF-IDF: demotes ubiquitous filler)
    (root / "KNOWS").mkdir(exist_ok=True)
    (root / "KNOWS" / "signals.md").write_text(
        frequent_words.signals_markdown(corpus_texts), encoding="utf-8")

    # final meta.json (preserves the skill_language chosen at distillation)
    meta = _write_meta(root, channel, opts.channel_urls, name, manifest,
                       partial=False,
                       skill_language=previous_meta.get("skill_language"))
    transcribed = meta["transcribed"]
    if meta["channel_language"]:
        print(f"  detected channel language: {meta['channel_language']}")

    # DELTA for re-distillation: NEW_SINCE.md lists only the new videos.
    # It ACCUMULATES across fetches (merge, not overwrite) until the agent
    # distills the delta and deletes the file.
    _write_delta(root, manifest, previous_ids)

    # citable topic → video+timestamp index (deterministic)
    index = build_index.build(root)
    print(f"  index.json: {index['chapter_count']} chapters indexed")

    # MindGraph: the channel's knowledge graph (concepts, communities, god nodes)
    def _mindgraph():
        g = build_graph.build(root)
        print(f"  MindGraph: {g['node_count']} concepts · "
              f"{g['community_count']} communities")

    # Classes: video taxonomy on format + topic (uses the MindGraph)
    def _classes():
        c = classify.classify_videos(root)
        print(f"  classes.json: formats {list(c['by_format'])[:4]}… · "
              f"{len(c['by_topic'])} topics")

    _step("MindGraph", _mindgraph)
    _step("Classes", _classes)

    # MIND scaffold with TODO markers (filled in by the agent). The
    # `if not exists` guard protects distillation done in previous runs.
    for rel, body in _scaffold.items():
        f = root / rel
        f.parent.mkdir(parents=True, exist_ok=True)
        if not f.exists():
            f.write_text(body.format(name=meta["channel"]), encoding="utf-8")

    # tools/: the generated skill is queryable on its own (hybrid BM25+semantic
    # RAG over video+timestamp) without depending on channel-to-skill.
    # search.py needs its atoms NEXT TO IT: source_md.py to parse the sources,
    # console.py so results with accented titles are not mangled on Windows.
    # Copy every one of them or the copied search.py dies on import.
    tools_dir = root / "tools"
    tools_dir.mkdir(exist_ok=True)
    for tool in ("search.py", "browse.py", "source_md.py", "console.py"):
        shutil.copy2(Path(__file__).resolve().parent / tool, tools_dir / tool)

    # links.md pre-populated from the descriptions (only if not yet distilled)
    def _links():
        if extract_links.write_links(root):
            print("  links.md pre-populated from the descriptions")

    # semantic layer of the search (optional: only if fastembed is installed)
    def _semantic():
        if search.build_semantic_index(root):
            print("  semantic index built (hybrid BM25+embeddings search)")
        else:
            print("  fastembed absent: search stays BM25 (pip install fastembed)")

    _step("Link extraction", _links)
    _step("Semantic index", _semantic)

    # sources from previous runs not in this listing (videos removed from the
    # channel or beyond --max): kept, but outside meta.json/graph.
    current_ids = {v["id"] for v in videos}
    orphans = [vid for vid in existing if vid not in current_ids]
    if orphans:
        print(f"  {len(orphans)} pre-existing sources outside this run (kept)")

    print(f"\n✓ Skeleton ready: {root}")
    print(f"  videos: {len(manifest)}  ·  with transcript: {transcribed}"
          f"  ·  words: {meta['total_words']:,}")
    print("  Next step: the agent distills sources/ → KNOWS/ THINKS/ SAYS/ + MIND.md")
    return 0


def _importable(module: str) -> bool:
    try:
        __import__(module); return True
    except Exception:
        return False


if __name__ == "__main__":
    raise SystemExit(main())
