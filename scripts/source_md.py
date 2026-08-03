"""Atom: parse the sections of a source markdown file (one file per video).

Single responsibility: this is the ONLY place that knows how a source file is
laid out. Every other atom (fetch, search, graph, index, links) asks this
module for a section instead of splitting on literal headings — a description
or comment that happens to contain the words "## Transcript" can no longer
break the pipeline.

New files carry an unambiguous HTML-comment marker right after the transcript
heading; legacy files (Italian headings, no marker) are still parsed via
line-anchored heading regexes.
"""
from __future__ import annotations

import re

# Written by channel_fetch right after the transcript heading. HTML comments
# never occur in YouTube descriptions/subtitles, so this is collision-proof.
TRANSCRIPT_MARKER = "<!-- transcript -->"

# Legacy fallbacks: heading must be an entire line (^...$), so a heading-like
# string INSIDE a description or comment line does not match.
_re_transcript_heading = re.compile(r"^##\s+(Transcript|Trascrizione)\s*$", re.MULTILINE)
_re_description_heading = re.compile(r"^##\s+(Description|Descrizione)\s*$", re.MULTILINE)
_re_any_heading = re.compile(r"^##\s+\S", re.MULTILINE)


def transcript_body(md: str) -> str:
    """Text of the transcript section (marker first, heading fallback).

    Returns "" when the file has no transcript section at all.
    """
    pos = md.find(TRANSCRIPT_MARKER)
    if pos != -1:
        return md[pos + len(TRANSCRIPT_MARKER):].strip()
    found = _re_transcript_heading.search(md)
    if found:
        return md[found.end():].strip()
    return ""


def description_body(md: str) -> str:
    """Text of the description section, up to the next '## ' heading."""
    found = _re_description_heading.search(md)
    if not found:
        return ""
    rest = md[found.end():]
    nxt = _re_any_heading.search(rest)
    return (rest[:nxt.start()] if nxt else rest).strip()
