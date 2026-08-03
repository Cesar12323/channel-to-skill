"""Atom: corpus text -> frequent words and phrases (deterministic).

Single responsibility: counting the lexicon. No semantics, no models.
It is the only part of the "signals" computed exactly rather than distilled
by the agent.
"""
from __future__ import annotations

import math
import re
from collections import Counter

# Compact IT+EN stopword set. Deliberately non-exhaustive: we want the
# creator's domain words to survive, removing only glue and spoken filler.
# (Bilingual because the corpora this skill targets are IT and/or EN videos.)
_stopwords = set(
    """
a ai al alla alle allo agli ad anche ancora avere c che chi ci co coi col come con cosa cui
da dai dal dalla dalle dallo dei del della delle dello di do e ed è era ecco gli ha hai hanno ho
i il in io la le li lo loro ma me mi ne né nei nel nella nelle nello no noi non o od ogni per più
po poi può perché qua quando quanto quale quali quella quelle quelli quello questa queste questi questo
qui se senza si sì sia siamo sono su sua sue sui sul sulla sulle suo te ti tra tu tuo tutto tutti
un una uno vi voi con cui essere fa fare fatto solo molto bene così dove mentre però quindi allora
the a an and or but if then of to in on at for with without by from as is are was were be been being
this that these those it its he she they we you i me my your our their his her them us not no yes do
does did done have has had having will would can could should may might must just very more most some
any all into out up down over under about than too so such only other another each which who whom whose
what when where why how here there now then thing things get got like also okay ok yeah gonna wanna
going want right actually know see guys really kind sort stuff basically literally obviously definitely
maybe pretty much lot lots even still back way ways one two three first second next last good great
let lets go come comes coming make makes making say says said tell tells using use used uses need needs
i'm it's that's we're there's you're don't doesn't didn't can't won't isn't aren't they're we've i've
you've he's she's what's let's that'll gonna wanna gotta i'll we'll you'll thing's
""".split()
)

_re_word = re.compile(r"[a-zàèéìòùA-ZÀÈÉÌÒÙ][a-zàèéìòùA-ZÀÈÉÌÒÙ'\-]{2,}")


def _tokenize(text: str) -> list[str]:
    return [w.lower() for w in _re_word.findall(text) if w.lower() not in _stopwords]


def top_words(text: str, n: int = 60) -> list[tuple[str, int]]:
    return Counter(_tokenize(text)).most_common(n)


def top_phrases(text: str, n: int = 40) -> list[tuple[str, int]]:
    tokens = _tokenize(text)
    pairs = Counter(
        f"{a} {b}" for a, b in zip(tokens, tokens[1:]) if len(a) > 2 and len(b) > 2
    )
    return pairs.most_common(n)


def simple_markdown(text: str, n_words: int = 60, n_phrases: int = 40) -> str:
    words = top_words(text, n_words)
    phrases = top_phrases(text, n_phrases)
    total = max(sum(c for _, c in words), 1)
    lines = ["# Signals — frequent words & phrases", ""]
    lines.append("> Deterministic word/phrase frequency over the whole corpus.")
    lines.append("> High-signal lexicon = the creator's recurring concepts.\n")
    lines.append("## Most frequent words\n")
    lines.append("| word | count | share |")
    lines.append("|------|------:|------:|")
    for w, c in words:
        lines.append(f"| {w} | {c} | {c/total*100:.1f}% |")
    lines.append("\n## Most frequent phrases (bigrams)\n")
    lines.append("| phrase | count |")
    lines.append("|--------|------:|")
    for p, c in phrases:
        lines.append(f"| {p} | {c} |")
    return "\n".join(lines) + "\n"


def _phrases(tokens: list[str]) -> list[str]:
    return [f"{a} {b}" for a, b in zip(tokens, tokens[1:]) if len(a) > 2 and len(b) > 2]


def tfidf_signals(documents: list[str], n_words: int = 60, n_phrases: int = 40,
                  df_ceiling: float = 0.60) -> tuple[list, list]:
    """TF-IDF-weighted signals over multiple documents (the videos): a word
    present in NEARLY ALL videos gets demoted (not distinctive). No deps."""
    n = max(len(documents), 1)
    doc_words = [_tokenize(d) for d in documents]
    doc_phrases = [_phrases(t) for t in doc_words]

    def _rank(doc_terms, how_many):
        tf = Counter()
        df = Counter()
        for terms in doc_terms:
            tf.update(terms)
            df.update(set(terms))
        ceiling = df_ceiling * n
        scores = {
            t: c * math.log((n + 1) / df[t])
            for t, c in tf.items() if 1 < df[t] <= ceiling
        }
        return sorted(scores.items(), key=lambda x: x[1], reverse=True)[:how_many]

    return _rank(doc_words, n_words), _rank(doc_phrases, n_phrases)


def signals_markdown(documents: list[str], n_words: int = 60, n_phrases: int = 40) -> str:
    words, phrases = tfidf_signals(documents, n_words, n_phrases)
    if not words:
        # corpus too small for TF-IDF (the df>1 filter discards everything,
        # e.g. a 1-3 video playlist): fall back to plain frequency.
        return simple_markdown("\n".join(documents), n_words, n_phrases)
    lines = ["# Signals — distinctive words & phrases (TF-IDF)", ""]
    lines.append("> TF-IDF weight across all videos: terms present everywhere (not")
    lines.append("> distinctive) are demoted. What remains is the real domain signal.\n")
    lines.append("## Most distinctive words\n")
    lines.append("| word | tf-idf weight |")
    lines.append("|------|--------------:|")
    for w, s in words:
        lines.append(f"| {w} | {s:.0f} |")
    lines.append("\n## Most distinctive phrases (bigrams)\n")
    lines.append("| phrase | tf-idf weight |")
    lines.append("|--------|--------------:|")
    for p, s in phrases:
        lines.append(f"| {p} | {s:.0f} |")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    import sys
    print(simple_markdown(open(sys.argv[1], encoding="utf-8").read()))
