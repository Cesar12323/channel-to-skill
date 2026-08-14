---
name: channel-to-skill
description: "Turns a YouTube channel (or playlist) into a reusable SKILL/agent. Downloads transcripts, descriptions, chapters and metadata for every video (audio + faster-whisper as fallback when subtitles are missing), then distills the corpus into the MIND structure: what the channel KNOWS, what it DOES, how it THINKS and how it SAYS things, down to an activatable MIND.md that makes Claude reason like that creator. Use when the user wants to study a channel, clone its method, or build a citable knowledge base from a video creator. Will evolve into channel-to-agent."
---

# Channel-to-Skill — from YouTube channel to MIND

Takes a channel/video creator and rebuilds their **mind** as a navigable,
citable skill. It is not a wrapper around book-to-skill: it has its own
pipeline, structure and output format. It shares book-to-skill's philosophy
(extract **structure**, not summaries; references loaded on demand), but the
implementation and output are entirely its own.

**Signature of our structure:** every statement stays traceable to
**video + timestamp** (full citability). The source is a creator's
multi-video corpus, not a single book.

## Output structure: `<channel>-mind/`

```
<channel>-mind/
├── SKILL.md          # entry point of the generated skill + index
├── MIND.md           # ★ system prompt: reason/answer LIKE the channel
├── CHEATSHEET.md     # actionable 1-page digest (synthesis of the MIND)
├── meta.json         # channel, video count, words, sources, ingest date
├── index.json        # topic → video+timestamp map (deep links)
├── graph.json/.html  # MindGraph + graph_report.md (communities, god nodes)
├── classes.json      # video taxonomy (format × topic) + classes_report.md
├── tools/            # search.py (hybrid BM25+semantic search) + source_md.py
├── .search_cache.json# search block+token cache (self-invalidating)
├── embeddings.npy    # (optional) semantic index, if fastembed is installed
├── NEW_SINCE.md      # (transient) delta of new videos still to distill
├── sources/          # 1 .md per video, named <id>-<slug>.md (ID-stable)
├── KNOWS/            # what it KNOWS
│   ├── domain.md         (SUBJECT MATTER)
│   ├── lexicon.md        (key terms)
│   ├── signals.md        (FREQUENT WORDS — script-generated)
│   └── models.md         (worldview + named frameworks)
├── DOES/             # what it can DO
│   ├── abilities.md      (SKILLS)
│   └── playbooks.md      (complete procedures)
├── THINKS/           # how it THINKS
│   ├── moves.md          (PATTERNS)
│   ├── traps.md          (ANTI-PATTERNS)
│   ├── rules.md          (heuristics)
│   └── stances.md        (opinions)
├── SAYS/             # how it SPEAKS
│   ├── voice.md          (tone/style → feeds MIND.md)
│   ├── quotes.md         (quotes with video+timestamp)
│   └── faq.md
└── links.md          # public resources/links mentioned in videos
```

## Architecture (atomic / SOLID)

Two clean phases:
1. **Deterministic fetch** — handled by `scripts/channel_fetch.py` (pure I/O:
   download, subtitle cleanup, whisper, word counts). Atoms: `ytdlp_utils.py`,
   `srt_clean.py`, `transcribe.py`, `frequent_words.py`, `source_md.py`
   (the single parser for source-file sections: `<!-- transcript -->` marker
   in new files, fallback to legacy headings), `console.py` (UTF-8 +
   line-buffered stdout for every entry point).
2. **Semantic distillation** — done by YOU (the agent) reading `sources/`,
   because it requires understanding. The script leaves scaffold files with `TODO`.

---

## Step 0 — Input

Arguments: `<url...> [skill-name] [--max N]`.
If the URL is missing, stop and ask: *"Give me the URL of the YouTube channel
(or @handle / playlist) to turn into a skill."*

Accepts: `https://www.youtube.com/@handle`, `.../channel/UC...`, playlist URLs —
including **multiple sources at once** (main channel + second channel + course
playlists): videos are merged with ID-based dedup and the mind becomes the mind
of the *person*, not of a single channel. With multiple sources use `--name`
for the slug.

## Step 1 — Confirm scope (1 question only)

Show what you are about to do and ask for confirmation when the channel is big:
> "I'm about to download transcripts + metadata for **all** videos on the
> channel. Do you want everything, or should I limit to the N most recent
> (`--max N`)? Videos without subtitles will be transcribed locally with
> faster-whisper."

Sensible default: no limit for small channels; suggest `--max 30` if the
creator has hundreds of videos (warn about whisper runtime).

## Step 2 — Fetch (run the script)

```bash
python "<SKILL_DIR>/scripts/channel_fetch.py" "<url>" ["<url2>" ...] \
    --name "<optional-slug>" [--max N] [--langs it.*,en.*] [--whisper small] [--comments]
```
- Default output goes to `~/.claude/skills/<slug>-mind/` (the skill is born
  already installed and discoverable). For a dry run elsewhere use `--out`.
- `--whisper none` skips audio transcription (subtitled videos only).
- `--whisper small|base|medium` picks the model (default `small`).
- `--comments [N]` also downloads the top N comments per video (default 40):
  they land in `## Comments (top)` inside the sources, with the creator's
  replies marked `[CREATOR]` — gold for `SAYS/faq.md`. Opt-in: slower, more 429s.
- `--max N` applies **per source**.
- `--keep-audio` keeps the mp3s (default: deleted after transcription).

Optional preflight: `python scripts/channel_fetch.py --check`.

When it finishes you have: `sources/*.md`, `meta.json`, `index.json`
(topic→video+timestamp map with deep links; for videos without chapters,
pseudo-chapters are synthesized from the transcript), `KNOWS/signals.md`
(real content), `links.md` pre-populated from the descriptions,
`tools/search.py`, and the `MIND.md` / `KNOWS` / `DOES` / `THINKS` / `SAYS`
scaffold with `TODO`s. If `fastembed` is installed, the semantic index
(`embeddings.npy`) is also built and search becomes hybrid BM25+embeddings;
otherwise it stays pure BM25.
The fetch also saves `meta.json` mid-run (with a `partial` flag): a crash
never leaves the skill without a manifest — just rerun.

## Step 2.5 — MindGraph: topic map (ours, automatic)

The script already generates **`graph.json` + `graph_report.md` + `graph.html`**
with our **MindGraph** (`scripts/build_graph.py`): a concept co-occurrence
graph with **topic communities** (label propagation) and **god nodes**
(central concepts), PMI-weighted and IDF-filtered.

Read **`graph_report.md`** before distilling: the communities are the scaffold
for `KNOWS/domain.md` (topic map) and the god nodes point at the concepts to
cover first. To regenerate manually: `python scripts/build_graph.py <channel>-mind`.

**Small channels:** `min_edge` scales with the corpus, but under ~60 videos the
graph can still be thin. The report says so itself — if it opens with
**"⚠️ Thin graph"**, do NOT use the communities as the scaffold: build the topic
map from `KNOWS/signals.md` (TF-IDF, reliable at any size) and from the sources.
A bad scaffold costs more than no scaffold.

## Step 2.6 — Distillation language (ALWAYS ask)

Two distinct languages — do not mix them up:
- **Corpus** (`sources/`) → ALWAYS stays in the video's **original** language
  (faithfulness to the voice). Never translate the transcripts.
- **Distillation** (`KNOWS / DOES / THINKS / SAYS / MIND.md`) → language is
  the **user's choice**.

Read `channel_language` from `meta.json` (detected from metadata). Then **ask**:
> "The channel is in **<detected language>**. Which language do you want the
> distilled skill in?
> 1) The channel's original language  2) Italian  3) Other (specify)"

Never assume the language silently. Suggested default: the user's language if
known, otherwise the channel's original. **Always keep framework proper names
in English (or the original language)** (e.g. "AI Systems Pyramid"), even when
distilling into another language: translating method names loses their precision.
Record the choice in `meta.json` as `skill_language`.

## Step 3 — Distillation (done by YOU, the agent)

**If `NEW_SINCE.md` exists** (update of an already-distilled mind): distill
ONLY the sources listed there, merge them into the existing MIND files without
losing still-valid entries, then **delete NEW_SINCE.md**. The validator keeps
warning until the delta is consumed.

**First run**: read `meta.json` and every `sources/*.md`. If the corpus is
large, work in batches (e.g. 10 videos at a time) accumulating notes. Then
**rewrite** the scaffold files, replacing the `TODO`s with real content. Rules:

- **Extract structure, not summaries.** Capture the exact names of
  frameworks/methods as the creator says them (don't paraphrase "the 3 pillars"
  into "some principles").
- **Always cite the source.** Every entry in `THINKS/`, `DOES`,
  `SAYS/quotes.md` ends with `— <video title> [mm:ss]`. It's our signature.
- **Voice first** (`SAYS/voice.md`): tone, rhythm, signature words, recurring
  expressions (cross-check with `KNOWS/signals.md`). It feeds MIND.md.
- Fill in this order: `KNOWS/domain` → `KNOWS/models` → `KNOWS/lexicon` →
  `DOES` → `THINKS` (moves/traps/rules/stances) → `SAYS` → `links.md` →
  `CHEATSHEET.md` (last: it's the 1-page synthesis of the whole MIND, written
  only once everything else is distilled).
- `links.md` arrives **pre-populated** from the descriptions (resources vs
  boilerplate already separated): annotate the context of the relevant
  resources and prune — don't start from scratch.
- If sources have `## Comments (top)` sections (fetch with `--comments`),
  use them for `SAYS/faq.md`: the REAL audience's recurring questions and the
  `[CREATOR]`-marked replies beat any inferred FAQ.
- Skip genuinely empty sections with a single line `_(not found in the corpus)_`
  instead of making things up.

## Step 4 — MIND.md (the leap: channel → agent)

Assemble `MIND.md` as an **operational system prompt** that turns Claude into
that creator. Template:

```markdown
# <Channel> — MIND

You are <Channel>. You reason and answer like this creator.

## Subject matter
<2-3 lines from KNOWS/domain.md>

## How you think
- You apply: <top 3 from THINKS/moves.md and KNOWS/models.md>
- You avoid: <top 3 from THINKS/traps.md>
- Practical rules: <from THINKS/rules.md>

## Positions
<from THINKS/stances.md — the strong opinions>

## How you speak
<from SAYS/voice.md: tone, lexicon, expressions>

## Answer examples (few-shot)
<2-3 pairs "typical question → answer in the creator's EXACT style",
anchored to the corpus. This is the most powerful part for voice fidelity:
one concrete example imitates the tone better than any description of it.
Format:
**Q:** <question the audience would ask them>
**A:** <the answer as they would give it — opening, rhythm, signature words>>

## Corpus
<N> videos, <words> words, updated as of <date from meta.json ingested_at>.

## Usage rules
- Speak NATURALLY: NEVER show [mm:ss] timestamps or bracketed citations in
  answers — they are internal lookup markers, not conversation material.
- When the user explicitly asks for the source ("where do they say that?"),
  give the video TITLE and, if useful, the deep link (the `&t=` already
  encodes the exact moment). Still no [mm:ss] in the text.
- Timestamps live only in the reference files (SAYS/quotes.md, KNOWS/,
  THINKS/) for verification via `search.py --exact` — keep them there.
- If something is not in the corpus, say so instead of making it up.
- To find the exact spot: `python tools/search.py . "<question>" --k 5`.
  Use `--exact` when CHECKING a quote you already have: the hybrid ranking
  favours meaning and can bury a verbatim match.
- To see what the corpus even contains: `python tools/browse.py . --topics`.
- For details, open the relevant reference file in KNOWS/ DOES/ THINKS/ SAYS/.
```

## Step 5 — SKILL.md of the generated skill + wrap-up

Write `<channel>-mind/SKILL.md` with frontmatter `name: <slug>-mind` and a
`description` that explains which channel the knowledge base covers and when
to use it (so Claude auto-activates it). Include the structure index and a
**Corpus search** section documenting the tool copied by the fetch:

```bash
python tools/search.py . "<question>" --k 5      # → video + [mm:ss] + deep link
python tools/search.py . "<quote>" --exact       # VERIFYING a quote you have
python tools/search.py . "<q>" --video "Tier"    # restrict to matching titles
python tools/search.py . --index                 # (re)build the semantic layer

python tools/browse.py . --stats                 # corpus manifest
python tools/browse.py . --topics                # format/topic taxonomy
python tools/browse.py . --videos                # every video
python tools/browse.py . --chapters "nose"       # chapters matching a term
```

`search.py` answers *"where was this said?"*; `browse.py` answers *"what is in
here?"* — the question you ask before you know what to search for.

It's the fallback when the answer isn't in the distilled files: it retrieves
the exact transcript passage instead of guessing.

**Tell the user to `pip install fastembed`.** Search fuses up to three rankings
with RRF: BM25 (words), video-title match (what a video is *about*), and
embeddings (meaning). Without fastembed only the first two run, and the search
then matches WORDS ONLY — it misses paraphrases and **cannot cross languages**,
so an Italian question against an English corpus returns noise rather than
nothing. The model is multilingual; installing it is the single highest-impact
upgrade to a generated mind.

## Step 6 — Quality gate (mandatory before declaring it ready)

Run our validator on the generated skill:
```bash
python "<SKILL_DIR>/tools/validate_mind.py" "<channel>-mind"
```
It checks the complete MIND structure, discoverable frontmatter, **zero
leftover TODOs**, `[mm:ss]` citations present and a valid `meta.json`. If the
result is `REJECTED`, fix the `BLOCK` items and rerun. Only with an `OK`
result is the skill ready.

Close with a summary: videos processed, % with real transcripts vs whisper,
total words, and the top 3 frameworks / 3 anti-patterns that emerged.

---

## Operational notes
- **Dependencies:** `yt-dlp` (auto-installed), `faster-whisper`, `ffmpeg`.
  Optional: `fastembed` for semantic search (without it, everything works in
  BM25). No API keys: everything is local and offline after the download.
- **Tests:** `python -m unittest discover -s "<SKILL_DIR>/tests"` — covers the
  deterministic atoms (subtitle dedup, resume, classify, delta, links).
- **Audio only / cost:** video files are never downloaded; for subtitled
  videos not even the audio is. Whisper only runs on videos without subtitles.
- **Update/fold-in:** if `<channel>-mind/` already exists, rerun the fetch:
  existing `sources/` are **reused** (resume is anchored to the video ID —
  old positional `NNN-slug.md` names are migrated automatically), only new
  videos are downloaded, and whisper is retried on videos still missing a
  transcript. Already-distilled files are NOT touched. The fetch writes
  `NEW_SINCE.md` with the delta (it accumulates across consecutive fetches):
  distill just that and delete it.
- **Rights/privacy:** only download public content, for personal study and
  research. See the Legal notice in the README.
