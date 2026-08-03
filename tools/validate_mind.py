"""Quality gate for a generated <channel>-mind/ skill.

Verifies that a MIND skill is complete, valid and discoverable before calling
it ready. Stricter than a plain SKILL.md lint because it checks the whole
MIND structure, leftover TODOs and the presence of citations.

Outcomes:
  BLOCK  -> breaks the skill or makes it undiscoverable (exit code 1)
  WARN   -> quality could be better, does not block

Usage:
  python validate_mind.py <path-to-mind-dir>
"""
from __future__ import annotations

import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8")
    except (AttributeError, ValueError):
        pass

# expected structure: required files (BLOCK if missing) and recommended (WARN)
_required = [
    "SKILL.md", "MIND.md", "meta.json",
    "KNOWS/domain.md", "KNOWS/signals.md", "KNOWS/models.md",
    "THINKS/moves.md", "THINKS/traps.md",
    "SAYS/voice.md",
]
_recommended = [
    "KNOWS/lexicon.md", "DOES/abilities.md", "THINKS/rules.md",
    "THINKS/stances.md", "SAYS/quotes.md", "SAYS/faq.md", "links.md",
    "index.json", "CHEATSHEET.md", "classes.json", "tools/search.py",
]

# both markers: "agent" (current scaffold) and "agente" (legacy minds)
_re_todo = re.compile(r"TODO\s*\((agent|agente)\)", re.IGNORECASE)
_re_frontmatter = re.compile(r"^---\s*\n(.*?)\n---", re.DOTALL)
_re_citation = re.compile(r"\[\d{1,2}:\d{2}\]")           # [mm:ss] marker
_reserved = {"anthropic", "claude"}                        # reserved words in the slug


class Report:
    def __init__(self) -> None:
        self.blocks: list[str] = []
        self.warnings: list[str] = []

    def block(self, msg: str) -> None:
        self.blocks.append(msg)

    def warn(self, msg: str) -> None:
        self.warnings.append(msg)

    def show(self, folder: Path) -> int:
        print(f"\nMIND validation: {folder.name}")
        print("=" * 48)
        for m in self.blocks:
            print(f"  BLOCK  {m}")
        for m in self.warnings:
            print(f"  WARN   {m}")
        if not self.blocks and not self.warnings:
            print("  ✓ all good")
        print("-" * 48)
        verdict = "REJECTED" if self.blocks else "OK"
        print(f"  Outcome: {verdict}  ({len(self.blocks)} block, {len(self.warnings)} warn)\n")
        return 1 if self.blocks else 0


def _check_frontmatter(skill_md: Path, rep: Report) -> None:
    text = skill_md.read_text(encoding="utf-8", errors="replace")
    found = _re_frontmatter.match(text)
    if not found:
        rep.block("SKILL.md without YAML frontmatter (--- ... ---): not discoverable.")
        return
    body = found.group(1)
    name = re.search(r"^name:\s*(.+)$", body, re.MULTILINE)
    descr = re.search(r"^description:\s*(.+)$", body, re.MULTILINE)
    if not name:
        rep.block("Frontmatter without 'name'.")
    else:
        slug = name.group(1).strip().strip('"').strip("'")
        if not re.fullmatch(r"[a-z0-9-]+", slug):
            rep.warn(f"'name' is not a clean slug (a-z0-9-): {slug!r}")
        if any(w in slug.lower() for w in _reserved):
            rep.block(f"'name' contains a reserved word {_reserved}: {slug!r}")
    if not descr:
        rep.block("Frontmatter without 'description' (needed for auto-activation).")
    elif len(descr.group(1).strip()) < 40:
        rep.warn("'description' very short: hurts the skill's auto-activation.")


def _check_structure(folder: Path, rep: Report) -> None:
    for rel in _required:
        if not (folder / rel).exists():
            rep.block(f"Required file missing: {rel}")
    for rel in _recommended:
        if not (folder / rel).exists():
            rep.warn(f"Recommended file absent: {rel}")
    sources = folder / "sources"
    if not sources.is_dir() or not any(sources.glob("*.md")):
        rep.block("sources/ empty or absent: no corpus, the skill has no sources.")
    if (folder / "NEW_SINCE.md").exists():
        rep.warn("NEW_SINCE.md present: there is a delta of new videos not yet "
                 "distilled (distill it and delete the file).")


def _check_distillation(folder: Path, rep: Report) -> None:
    leftovers = []
    for md in folder.rglob("*.md"):
        if md.parent.name == "sources":
            continue
        if _re_todo.search(md.read_text(encoding="utf-8", errors="replace")):
            leftovers.append(md.relative_to(folder).as_posix())
    for rel in leftovers:
        rep.block(f"Incomplete distillation: leftover TODO in {rel}")

    # citability: moves/traps/quotes should cite the source [mm:ss]
    for rel in ("THINKS/moves.md", "THINKS/traps.md", "SAYS/quotes.md"):
        f = folder / rel
        if f.exists() and rel not in leftovers:
            if not _re_citation.search(f.read_text(encoding="utf-8", errors="replace")):
                rep.warn(f"{rel}: no [mm:ss] citation — loses traceability.")


def _check_meta(folder: Path, rep: Report) -> None:
    meta = folder / "meta.json"
    if not meta.exists():
        return
    try:
        data = json.loads(meta.read_text(encoding="utf-8", errors="replace"))
    except json.JSONDecodeError as error:
        rep.block(f"meta.json is not valid JSON: {error}")
        return
    if not data.get("videos"):
        rep.warn("meta.json: 'videos' list is empty.")
    if data.get("partial"):
        rep.block("meta.json is partial: the fetch was interrupted, rerun it.")
    transcribed = data.get("transcribed", 0)
    total = data.get("video_count", 0)
    if total and transcribed / total < 0.5:
        rep.warn(f"Only {transcribed}/{total} videos with a transcript: thin corpus.")
    # freshness: an old MIND speaks for a creator who has moved on since
    when = data.get("ingested_at", "")
    try:
        age_days = (datetime.now(timezone.utc)
                    - datetime.fromisoformat(when)).days
        if age_days > 180:
            rep.warn(f"Dated corpus ({age_days} days since ingest): "
                     "rerun the fetch for the delta.")
    except ValueError:
        pass


def validate(folder: Path) -> int:
    rep = Report()
    if not folder.is_dir():
        print(f"Folder does not exist: {folder}")
        return 1
    skill_md = folder / "SKILL.md"
    if skill_md.exists():
        _check_frontmatter(skill_md, rep)
    else:
        rep.block("SKILL.md absent: the skill does not exist for the host.")
    _check_structure(folder, rep)
    _check_distillation(folder, rep)
    _check_meta(folder, rep)
    return rep.show(folder)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python validate_mind.py <path-to-mind-dir>")
        raise SystemExit(2)
    raise SystemExit(validate(Path(sys.argv[1])))
