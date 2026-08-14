# channel-to-skill

Turn a **YouTube channel** (or playlist) into a reusable, citable
**skill/agent** for Claude Code. Own pipeline, inspired by `book-to-skill`
but not derived from it.

*[Versione italiana più in basso](#italiano).*

## Usage
```
/channel-to-skill https://www.youtube.com/@channelname
/channel-to-skill https://www.youtube.com/@channelname skill-name --max 30
```

## What it does
1. **Deterministic fetch** (`scripts/channel_fetch.py`): lists the videos,
   downloads subtitles + description + chapters + metadata; for videos without
   subtitles it downloads the audio and transcribes locally with
   **faster-whisper**. Computes the *frequent words*. Output:
   `<channel>-mind/sources/*.md` + `meta.json` + `KNOWS/signals.md`.
2. **Agentic distillation** (driven by `SKILL.md`): Claude reads the corpus and
   fills in the **MIND** structure → `KNOWS / DOES / THINKS / SAYS` + `MIND.md`
   (the system prompt that makes Claude reason like the channel).

## Generated structure
`<channel>-mind/` → `MIND.md`, `sources/`, `KNOWS/`, `DOES/`, `THINKS/`,
`SAYS/`, `links.md`, `meta.json`. Every statement is traceable to
**video + timestamp**.

## Installation
```bash
git clone https://github.com/Cesar12323/channel-to-skill.git ~/.claude/skills/channel-to-skill
python ~/.claude/skills/channel-to-skill/scripts/channel_fetch.py --check
pip install fastembed        # optional but strongly recommended, see below
```
On Windows the skills folder is `%USERPROFILE%\.claude\skills\`. The `--check`
preflight verifies the dependencies; `yt-dlp` bootstraps itself on first run.
Then, inside Claude Code, type `/channel-to-skill <channel-url>`.

### Why `fastembed` matters
Without it, search matches **words only**. It misses paraphrases, and it
**cannot cross languages** — an Italian question against an English corpus
returns noise instead of nothing. With it, search fuses three rankings (BM25 +
video-title match + multilingual embeddings) and handles both. It is the single
highest-impact upgrade to a generated mind.

## Querying a generated mind
```bash
python tools/search.py . "your question" --k 5   # → video + [mm:ss] + deep link
python tools/search.py . "a quote" --exact       # VERIFYING a quote you already have
python tools/search.py . "q" --video "Tier"      # restrict to matching titles
python tools/search.py . --index                 # (re)build the semantic layer

python tools/browse.py . --stats                 # corpus manifest
python tools/browse.py . --topics                # format/topic taxonomy
python tools/browse.py . --chapters "nose"       # chapters matching a term
```
`search.py` answers *"where was this said?"*, `browse.py` answers *"what is in
here?"*. Use `--exact` when you are checking a quote you already have: the
hybrid ranking favours meaning and can bury a verbatim match.

## Atoms (SOLID)
- `console.py` — UTF-8 + line-buffered stdout for every entry point (accented titles survive on Windows; progress is visible when piped)
- `browse.py` — navigate the catalogue: `--videos`, `--topics`, `--chapters TEXT`, `--stats`
- `ytdlp_utils.py` — yt-dlp bootstrap, channel enumeration, sub/audio fetch
- `srt_clean.py` — subtitles → clean text + timestamped cues
- `transcribe.py` — audio → text (faster-whisper, offline)
- `frequent_words.py` — word/bigram counts (deterministic)
- `source_md.py` — single parser for source sections (`<!-- transcript -->` marker, legacy-heading fallback)
- `extract_links.py` — mines the descriptions for public resources, separating them from per-video boilerplate → pre-populated `links.md`
- `build_index.py` — index.json: topic→video+timestamp map with deep links
- `build_graph.py` — MindGraph: knowledge graph (concepts, PMI communities, god nodes) → graph.json/report/html
- `search.py` — hybrid BM25+semantic retrieval with on-disk cache: query → exact passages (video+timestamp+deep link)
- `classify.py` — video classifier: format (tutorial/course/…) + topic (community) → classes.json/report
- `channel_fetch.py` — orchestrator + MIND scaffold

## Dependencies
`yt-dlp` (auto-installed on first run), `faster-whisper`, `ffmpeg`.
Optional: `fastembed` for hybrid semantic search (pure BM25 without it).
No API keys — everything runs locally.

## Tests
```bash
python -m unittest discover -s tests
```

## Legal notice
This tool downloads publicly available content (subtitles, descriptions,
metadata, and audio for transcription only) for **personal study and
research**. Before using it, make sure your use complies with YouTube's Terms
of Service and the copyright laws of your country. The generated MIND is a
study aid: do **not** redistribute the downloaded transcripts, do not present
the generated agent as the real creator, and do not use it to impersonate
anyone. The transcripts and the creator's words remain the property of their
respective owners. You are responsible for how you use this tool.

## Roadmap
→ `channel-to-agent`: `MIND.md` becomes a standalone spawnable agent.

## Credits
Created by Cesare Creatura with the support of Claude Fable 5 (Anthropic).

## License
MIT — see [LICENSE](LICENSE).

---

## Italiano

Trasforma un **canale YouTube** (o playlist) in una **skill/agente**
riutilizzabile e citabile per Claude Code.

**Uso:** `/channel-to-skill https://www.youtube.com/@nomecanale [nome-skill] [--max 30]`

**Come funziona:** prima il fetch deterministico (sottotitoli, descrizioni,
capitoli, metadati; whisper locale per i video senza sottotitoli), poi la
distillazione agentica nella struttura MIND (`KNOWS / DOES / THINKS / SAYS` +
`MIND.md`, il system prompt che fa ragionare Claude come il canale). Ogni
affermazione è tracciabile a **video + timestamp**.

**Installazione:** clona il repo in `~/.claude/skills/channel-to-skill`
(`%USERPROFILE%\.claude\skills\` su Windows), poi
`python scripts/channel_fetch.py --check` per verificare le dipendenze.

**Nota legale:** lo strumento scarica solo contenuti pubblici per studio
personale e ricerca. Verifica che l'uso rispetti i Termini di Servizio di
YouTube e il diritto d'autore del tuo paese. Non ridistribuire le trascrizioni
scaricate e non spacciare l'agente generato per il creator reale. Sei
responsabile dell'uso che ne fai.

**Crediti:** creato da Cesare Creatura con il supporto di Claude Fable 5
(Anthropic). Licenza MIT.
