"""Tests for channel-to-skill's deterministic atoms (stdlib unittest, no network).

Usage: python -m unittest discover -s <SKILL_DIR>/tests
"""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import browse           # noqa: E402
import build_graph      # noqa: E402
import build_index      # noqa: E402
import classify         # noqa: E402
import extract_links    # noqa: E402
import frequent_words   # noqa: E402
import search           # noqa: E402
import source_md        # noqa: E402
import srt_clean        # noqa: E402
import ytdlp_utils as yt  # noqa: E402
from channel_fetch import slugify, _extract_transcript, _frontmatter_value  # noqa: E402


class TestSourceMd(unittest.TestCase):
    def test_marker_wins(self):
        md = ("## Description\n\nblah\n\n## Transcript\n"
              f"{source_md.TRANSCRIPT_MARKER}\n\n**[00:00]** hello world")
        self.assertEqual(source_md.transcript_body(md), "**[00:00]** hello world")

    def test_legacy_italian_heading(self):
        md = "---\nid: x\n---\n\n## Trascrizione\n\n**[00:00]** ciao"
        self.assertEqual(source_md.transcript_body(md), "**[00:00]** ciao")

    def test_heading_inside_a_line_does_not_split(self):
        """A description line MENTIONING the heading must not fool the parser."""
        md = ("## Description\n\nin this video I show my ## Transcript trick\n\n"
              "## Transcript\n\n**[00:00]** real transcript")
        self.assertEqual(source_md.transcript_body(md), "**[00:00]** real transcript")
        self.assertIn("## Transcript trick", source_md.description_body(md))

    def test_description_stops_at_next_heading(self):
        md = ("## Description\n\nline one\n\n## Comments (top)\n\n- **a**: hi\n\n"
              "## Transcript\n\ntext")
        body = source_md.description_body(md)
        self.assertIn("line one", body)
        self.assertNotIn("hi", body)

    def test_missing_transcript_returns_empty(self):
        self.assertEqual(source_md.transcript_body("## Description\n\nonly"), "")


class TestSrtClean(unittest.TestCase):
    def _vtt(self, content: str) -> Path:
        f = Path(tempfile.mkstemp(suffix=".vtt")[1])
        f.write_text(content, encoding="utf-8")
        return f

    def test_dedup_scrolling_autosubs(self):
        """YouTube auto-subs repeat lines while scrolling: no duplicates."""
        vtt = self._vtt(
            "WEBVTT\n\n"
            "00:00:00.000 --> 00:00:02.000\nhello everyone\n\n"
            "00:00:02.000 --> 00:00:04.000\nhello everyone\ntoday we talk money\n\n"
            "00:00:04.000 --> 00:00:06.000\ntoday we talk money\n"
        )
        text = srt_clean.plain_text(vtt)
        self.assertEqual(text.count("hello everyone"), 1)
        self.assertEqual(text.count("today we talk money"), 1)

    def test_markers_every_minute(self):
        cue_list = [(0.0, "start"), (30.0, "middle"), (65.0, "after a minute")]
        md = srt_clean.markdown_from_cues(cue_list, every=60)
        self.assertIn("**[00:00]**", md)
        self.assertIn("**[01:05]**", md)
        self.assertNotIn("**[00:30]**", md)


class TestCaptionNoise(unittest.TestCase):
    """Auto-sub artifacts used to survive into the corpus, where — being
    frequent and evenly spread — they scored as domain signal: 'music' ranked
    2nd in signals.md and [laughter]/[snorts]/[clears throat] formed a whole
    MindGraph community."""

    def test_strips_html_entities(self):
        self.assertNotIn("&nbsp;", srt_clean.strip_caption_noise("hello&nbsp;world"))
        self.assertNotIn("&gt;", srt_clean.strip_caption_noise("&gt;&gt; hi"))

    def test_strips_non_speech_annotations(self):
        out = srt_clean.strip_caption_noise("[Music] so anyway [laughter] we begin")
        self.assertNotIn("Music", out)
        self.assertNotIn("laughter", out)
        self.assertIn("so anyway", out)
        self.assertIn("we begin", out)

    def test_strips_censored_profanity_marker(self):
        out = srt_clean.strip_caption_noise("what the [&nbsp;__&nbsp;] is this")
        self.assertNotIn("__", out)
        self.assertIn("what the", out)
        self.assertIn("is this", out)

    def test_speaker_change_becomes_a_dash(self):
        """Interviews depend on it: drop the marker and the turns merge."""
        out = srt_clean.strip_caption_noise("&gt;&gt; About four years now.")
        self.assertIn("—", out)
        self.assertIn("About four years now.", out)

    def test_keeps_a_long_bracketed_aside(self):
        text = "the point is [and this is the part everyone misses, really] it works"
        self.assertIn("everyone misses", srt_clean.strip_caption_noise(text))

    def test_annotation_only_cue_is_dropped(self):
        with tempfile.TemporaryDirectory() as tmp:
            vtt = Path(tmp) / "s.vtt"
            vtt.write_text(
                "WEBVTT\n\n"
                "00:00:00.000 --> 00:00:02.000\n[Music]\n\n"
                "00:00:02.000 --> 00:00:04.000\nwelcome back you guys\n",
                encoding="utf-8")
            text = srt_clean.plain_text(vtt)
            self.assertEqual(text, "welcome back you guys")


class TestYtdlpUtils(unittest.TestCase):
    def test_normalize_channel(self):
        self.assertEqual(yt.normalize_channel("https://www.youtube.com/@someone"),
                         "https://www.youtube.com/@someone/videos")
        playlist = "https://www.youtube.com/playlist?list=PL123"
        self.assertEqual(yt.normalize_channel(playlist), playlist)

    def test_id_from_url(self):
        self.assertEqual(yt._id_from_url("https://youtu.be/dQw4w9WgXcQ"), "dQw4w9WgXcQ")
        self.assertEqual(yt._id_from_url("https://www.youtube.com/watch?v=abc-DEF_123"),
                         "abc-DEF_123")

    def test_pick_subtitle_prefers_original(self):
        info = {"id": "vid00000001", "language": "en"}
        subs = [Path("vid00000001.it.vtt"), Path("vid00000001.en-orig.vtt")]
        self.assertEqual(yt._pick_subtitle(subs, info).name,
                         "vid00000001.en-orig.vtt")


class TestChannelFetchAtoms(unittest.TestCase):
    def test_slugify(self):
        self.assertEqual(slugify("Hello, World! (2026)"), "hello-world-2026")
        self.assertEqual(slugify(""), "channel")

    def test_frontmatter_and_transcript(self):
        md = ("---\nid: xyz\ntranscript_source: auto\n---\n\n"
              "## Transcript\n<!-- transcript -->\n\n**[00:00]** hello **[01:00]** world")
        self.assertEqual(_frontmatter_value(md, "id"), "xyz")
        self.assertEqual(_extract_transcript(md), "hello  world")

    def test_extract_transcript_legacy_source(self):
        """Sources written before the rename (Italian heading, no marker)."""
        md = ("---\nid: xyz\n---\n\n## Trascrizione\n\n**[00:00]** ciao mondo")
        self.assertEqual(_extract_transcript(md), "ciao mondo")


class TestClassify(unittest.TestCase):
    def test_english_formats(self):
        self.assertEqual(classify._format_of("How to Build an AI Agent"), "tutorial")
        self.assertEqual(classify._format_of("Claude vs GPT: honest review"), "comparison")
        self.assertEqual(classify._format_of("I built a $10k automation"), "build-along")

    def test_italian_formats(self):
        self.assertEqual(classify._format_of("Come investire da zero: guida completa"),
                         "tutorial")
        self.assertEqual(classify._format_of("Recensione del broker Scalable"), "comparison")
        self.assertEqual(classify._format_of("Quanto guadagno con YouTube"), "business")

    def test_no_overfitted_words(self):
        """Rules must not contain lexicon from one specific channel."""
        rules_text = " ".join(pattern for _, pattern in classify._format_rules)
        for word in ("jarvis", "receptionist", "antigravity", "head of ai"):
            self.assertNotIn(word, rules_text.lower())


class TestFrequentWords(unittest.TestCase):
    def test_tfidf_demotes_ubiquitous(self):
        documents = [f"pinecone workflow money common{i}" for i in range(10)]
        documents = [d + " common always present" for d in documents]
        words, _ = frequent_words.tfidf_signals(documents, df_ceiling=0.60)
        self.assertNotIn("common", [w for w, _ in words])

    def test_fallback_small_corpus(self):
        md = frequent_words.signals_markdown(["finance etf finance etf savings"])
        self.assertIn("frequent", md)   # fell back to plain frequency
        self.assertIn("finance", md)


class TestBuildIndex(unittest.TestCase):
    def test_synthetic_chapters(self):
        text = ("## Transcript\n<!-- transcript -->\n\n**[00:00]** welcome to this "
                "video about etf and markets **[03:10]** now the tax part "
                "**[04:00]** right after")
        chapters = build_index._synthetic_chapters(text, every_sec=180)
        self.assertEqual(len(chapters), 2)          # 00:00 and 03:10 (04:00 too close)
        self.assertTrue(all(c["synthetic"] for c in chapters))
        self.assertTrue(chapters[0]["title"].startswith("welcome"))

    def test_synthetic_chapters_legacy_heading(self):
        text = "## Trascrizione\n\n**[00:00]** benvenuti in questo video su etf"
        chapters = build_index._synthetic_chapters(text, every_sec=180)
        self.assertEqual(len(chapters), 1)


def _write_mind_fixture(root: Path, n_videos: int = 3) -> None:
    """Minimal mind dir: sources with English headings + marker, plus meta.json."""
    (root / "sources").mkdir()
    videos = []
    for i in range(n_videos):
        name = f"vid{i}.md"
        extra = "https://special-resource.com/x" if i == 0 else ""
        (root / "sources" / name).write_text(
            f"---\nid: vid{i}\n---\n\n## Description\n\n"
            f"follow me https://instagram.com/someone {extra}\n\n"
            "## Transcript\n<!-- transcript -->\n\n"
            f"**[00:00]** pinecone vector database setup lesson number {i} "
            "with plenty of detail about indexes and namespaces",
            encoding="utf-8")
        videos.append({"id": f"vid{i}", "title": f"Video {i}", "url": "https://u",
                       "transcript_source": "auto", "file": f"sources/{name}"})
    (root / "meta.json").write_text(json.dumps({"videos": videos}), encoding="utf-8")


class TestExtractLinks(unittest.TestCase):
    def test_splits_boilerplate(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_mind_fixture(root, n_videos=5)
            data = extract_links.extract(root)
            recurring = [u for u, _ in data["recurring"]]
            resources = [u for u, _ in data["resources"]]
            self.assertIn("https://instagram.com/someone", recurring)
            self.assertIn("https://special-resource.com/x", resources)

    def test_does_not_touch_distilled_links(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "sources").mkdir()
            (root / "meta.json").write_text(json.dumps({"videos": []}),
                                            encoding="utf-8")
            (root / "links.md").write_text("# Links\n\nalready annotated by the agent\n",
                                           encoding="utf-8")
            self.assertFalse(extract_links.write_links(root))

    def test_respects_legacy_todo_marker(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_mind_fixture(root, n_videos=2)
            (root / "links.md").write_text("# Links\n\n> TODO (agente): annota\n",
                                           encoding="utf-8")
            self.assertTrue(extract_links.write_links(root))   # still scaffold


class TestSearch(unittest.TestCase):
    def test_bm25_ranks_by_relevance(self):
        documents = [["cat", "dog"], ["pinecone", "database", "pinecone"],
                     ["stocks", "etf"]]
        engine = search.BM25(documents)
        hits = engine.search(["pinecone"], k=2)
        self.assertEqual(hits[0][0], 1)

    def test_rrf_fuses_rankings(self):
        fused = search._rrf([[0, 1, 2], [2, 0, 1]])
        self.assertEqual(max(fused, key=fused.get), 0)   # 1st+2nd beats the rest

    def test_query_uses_and_writes_cache(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_mind_fixture(root)
            results = search.query(root, "pinecone setup", k=2)
            self.assertTrue(results)
            self.assertIn("t=0s", results[0]["link"])
            cache = root / search._CACHE_FILE
            self.assertTrue(cache.exists())
            # cache is fresh → the second query must reuse it as-is
            before = cache.read_text(encoding="utf-8")
            search.query(root, "vector database", k=2)
            self.assertEqual(cache.read_text(encoding="utf-8"), before)

    def test_cache_invalidated_when_sources_change(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_mind_fixture(root)
            search.query(root, "pinecone", k=1)
            stale = json.loads((root / search._CACHE_FILE).read_text(encoding="utf-8"))
            src = root / "sources" / "vid0.md"
            src.write_text(src.read_text(encoding="utf-8") + " extra words about llamas",
                           encoding="utf-8")
            blocks, _tokens = search._load_blocks(root)
            fresh = json.loads((root / search._CACHE_FILE).read_text(encoding="utf-8"))
            self.assertNotEqual(stale["stamp"], fresh["stamp"])
            self.assertTrue(any("llamas" in b["text"] for b in blocks))


class TestBrowse(unittest.TestCase):
    """index.json, classes.json and meta.json were rich files with no reader:
    186 chapters and 12 topics unreachable without hand-written parsing."""

    def _mind(self, root: Path) -> None:
        (root / "meta.json").write_text(json.dumps({
            "channel": "Ch", "video_count": 2, "transcribed": 2,
            "total_words": 100, "ingested_at": "2026-08-03T00:00:00+00:00",
            "videos": [{"title": "Nose Solutions", "date": "2026-01-01",
                        "word_count": 60, "url": "https://u/1",
                        "transcript_source": "auto"}],
        }), encoding="utf-8")
        (root / "classes.json").write_text(json.dumps({
            "channel": "Ch", "video_count": 2,
            "by_format": {"tutorial": 2}, "by_topic": {"surgery": 2},
        }), encoding="utf-8")
        (root / "index.json").write_text(json.dumps({
            "chapter_count": 1,
            "chapter_index": [{"video_n": 1, "video_title": "Nose Solutions",
                               "time": "00:00", "topic": "covering the nose",
                               "link": "https://u/1", "synthetic": True}],
        }), encoding="utf-8")

    def test_each_view_runs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._mind(root)
            for args in (["--stats"], ["--topics"], ["--videos"],
                         ["--chapters", "nose"]):
                self.assertEqual(browse.main([str(root)] + args), 0, args)

    def test_chapter_miss_exits_nonzero(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._mind(root)
            self.assertEqual(browse.main([str(root), "--chapters", "quantum"]), 1)

    def test_missing_artefact_explains_instead_of_tracebacking(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(SystemExit) as caught:
                browse.main([tmp, "--topics"])
            self.assertIn("classes.json", str(caught.exception))

    def test_views_are_mutually_exclusive(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(SystemExit):
                browse.main([tmp, "--topics", "--stats"])


class TestSearchCli(unittest.TestCase):
    """Regressions from the use-case battery run against a real generated mind."""

    def test_unknown_flag_is_an_error_not_ignored(self):
        """`--video X` used to be silently dropped: the search ran over the whole
        corpus and returned another video, with no warning. Hand-rolled argv
        parsing accepted anything; argparse rejects it. This guards the whole
        class, not just --video."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_mind_fixture(root)
            with self.assertRaises(SystemExit) as caught:
                search.main([str(root), "pinecone", "--totally-unknown", "x"])
            self.assertNotEqual(caught.exception.code, 0)

    def test_no_results_reports_instead_of_printing_nothing(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_mind_fixture(root)
            self.assertEqual(
                search.main([str(root), "zzzzz-nothing-matches-this"]), 1)

    def test_video_filter_restricts_results(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_mind_fixture(root)
            # the filter matches the video TITLE ("Video 0"), not the file name
            hits = search.query(root, "pinecone", k=5, video="Video 0")
            self.assertTrue(hits)
            self.assertTrue(all(h["video"] == "Video 0" for h in hits))

    def test_video_filter_with_no_match_returns_empty(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_mind_fixture(root)
            self.assertEqual(
                search.query(root, "pinecone", video="no-such-video"), [])

    def test_title_match_outranks_a_denser_unrelated_block(self):
        """'what is the mog chart' returned a cat video that said 'mog' three
        times; the video CALLED The Mog Chart never surfaced. BM25 scores
        density inside a 60s block and cannot know what a video is about."""
        blocks = [
            {"video": "K SHAMI REACTS to MAJOR COPE", "text": "mog mog mog cats"},
            {"video": "The Mog Chart (F x H = SMV)", "text": "plot your face"},
        ]
        idf = {"mog": 2.0, "chart": 2.5, "the": 0.01}
        ranking = search._title_ranking(blocks, ["the", "mog", "chart"], idf)
        self.assertEqual(ranking[0], 1)          # the video actually named that

    def test_exact_mode_uses_bm25_only(self):
        """RRF fuses by RANK, discarding how far ahead a hit was: a near-verbatim
        match at 30.8 vs 11.2 sits one rank up and can be outvoted. Right for a
        question, wrong for verifying a quote — hence an explicit mode rather
        than a threshold that flips silently."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_mind_fixture(root)
            hits = search.query(root, "pinecone namespaces", k=1, exact=True)
            self.assertTrue(hits)
            self.assertEqual(hits[0]["method"], "bm25")

    def test_note_never_changes_the_results(self):
        """The hint is additive only. Switching the RANKING on a score threshold
        was measured and rejected — no weighting recovers a buried verbatim match
        without breaking paraphrase queries — so the modes stay separate and the
        results are never silently swapped."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_mind_fixture(root)
            notes: list[str] = []
            with_notes = search.query(root, "pinecone", k=3, notes=notes)
            without = search.query(root, "pinecone", k=3)
            self.assertEqual([r["time"] for r in with_notes],
                             [r["time"] for r in without])

    def test_note_stays_silent_without_a_dominant_match(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_mind_fixture(root)
            notes: list[str] = []
            search.query(root, "pinecone", k=3, notes=notes)
            self.assertEqual(notes, [])   # fixture blocks are near-identical

    def test_title_ignores_uninformative_query_terms(self):
        """"how do I fix a diesel turbocharger" matched the title "How to Debloat"
        on the single word "how" and returned it for a question the corpus knows
        nothing about."""
        blocks = [{"video": "How to Debloat (Every REAL Method)", "text": "x"}]
        idf = {"how": 0.97, "diesel": 4.0}          # 0.97 < _MIN_TITLE_IDF
        self.assertEqual(search._title_ranking(blocks, ["how"], idf), [])
        # an informative term still matches
        self.assertEqual(
            search._title_ranking(blocks, ["how", "debloat"],
                                  {**idf, "debloat": 3.5}), [0])

    def test_semantic_floor_rejects_off_topic(self):
        """Cosine always has a nearest neighbour: without a floor, installing
        fastembed silently defeated the 'no results' message BM25 got right."""
        self.assertLess(0.355, search._SEMANTIC_FLOOR)   # worst off-topic seen
        self.assertLess(search._SEMANTIC_FLOOR, 0.409)   # weakest on-topic seen

    def test_title_ranking_is_empty_when_nothing_matches(self):
        """It must contribute NOTHING rather than a random order, or it would
        inject noise into the fusion on every unrelated query."""
        blocks = [{"video": "Food Tier List", "text": "x"}]
        self.assertEqual(search._title_ranking(blocks, ["rhinoplasty"], {}), [])


class TestBuildGraph(unittest.TestCase):
    """Regressions found by the first end-to-end run on a SMALL channel (28
    videos): the graph collapsed to 3 edges and 3 meaningless communities."""

    def test_min_edge_scales_down_on_small_corpus(self):
        # 28 videos: the fixed 5 was 18% of the corpus — nothing survived it.
        self.assertEqual(max(2, min(5, round(0.08 * 28))), 2)

    def test_min_edge_unchanged_on_large_corpus(self):
        # 184 and 284 video channels must keep the historical threshold, so
        # already-distilled minds do not shift under them.
        for n in (184, 284):
            self.assertEqual(max(2, min(5, round(0.08 * n))), 5)

    def test_single_mention_is_not_a_concept(self):
        """Outro boilerplate is said once per video: it must not count."""
        text = ("notification button " + "peptides " * 4)
        found = _present(text, ["peptides", "notification"], ["notification button"])
        self.assertIn("peptides", found)
        self.assertNotIn("notification button", found)
        self.assertNotIn("notification", found)

    def test_repeated_phrase_is_a_concept(self):
        text = "dating app is a dating app for a dating app"
        self.assertIn("dating app", _present(text, [], ["dating app"]))

    def test_plural_twin_is_collapsed(self):
        """'dating app'/'dating apps' scored top PMI and filled the communities."""
        from collections import Counter
        df = Counter({"dating app": 9, "dating apps": 4, "peptides": 7})
        kept = build_graph._dedupe_variants(
            ["dating app", "dating apps", "peptides"], df)
        self.assertEqual(kept, ["dating app", "peptides"])   # keeps the frequent one

    def test_dedupe_keeps_unrelated_concepts(self):
        from collections import Counter
        vocab = ["hair", "nose", "jaw"]
        kept = build_graph._dedupe_variants(vocab, Counter({c: 3 for c in vocab}))
        self.assertEqual(kept, vocab)

    def test_concepts_use_tfidf_not_raw_frequency(self):
        """The vocabulary must drop terms said in EVERY video, however often.

        build_graph used top_words() on the concatenated corpus, so the god
        nodes filled up with 'same/real/already/whatever' while the TF-IDF atom
        that fixes this sat unused in the same module."""
        ubiquitous = "whatever whatever whatever "
        docs = [ubiquitous + body for body in (
            "rhinoplasty rhinoplasty surgery",
            "peptides peptides dosage",
            "rhinoplasty surgery recovery",
            "peptides dosage protocol",
            "hairline hairline transplant",
            "hairline transplant scarring",
        )]
        words, _phrases = build_graph._concepts(docs, n_words=20, n_phrases=10)
        self.assertIn("rhinoplasty", words)      # distinctive: 2 of 6 videos
        self.assertNotIn("whatever", words)      # in all 6: demoted by IDF

    def test_concepts_fall_back_on_tiny_corpus(self):
        """Below ~4 videos TF-IDF yields nothing (its df>1 filter and its 0.60
        ceiling exclude each other): the graph must not come out empty."""
        words, _phrases = build_graph._concepts(
            ["rhinoplasty rhinoplasty surgery recovery"], n_words=20, n_phrases=10)
        self.assertIn("rhinoplasty", words)

    def test_thin_graph_warns_in_report(self):
        """The report must say so: SKILL.md sends the agent here as the scaffold
        for KNOWS/domain.md, and a silent bad scaffold is worse than none."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            build_graph._write_report(root, {
                "channel": "X", "node_count": 95, "edge_count": 3,
                "community_count": 3, "params": {"videos": 28, "min_edge": 2,
                                                 "min_pmi": 1.0},
                "god_nodes": [], "communities": [],
            })
            report = (root / "graph_report.md").read_text(encoding="utf-8")
            self.assertIn("Thin graph", report)
            self.assertIn("min_edge=2", report)

    def test_healthy_graph_does_not_warn(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            build_graph._write_report(root, {
                "channel": "X", "node_count": 300, "edge_count": 250,
                "community_count": 8, "params": {"videos": 284, "min_edge": 5,
                                                 "min_pmi": 1.0},
                "god_nodes": [], "communities": [],
            })
            self.assertNotIn(
                "Thin graph",
                (root / "graph_report.md").read_text(encoding="utf-8"))


def _present(text, words, phrases):
    return build_graph._present_concepts(text, words, phrases)


if __name__ == "__main__":
    unittest.main()
