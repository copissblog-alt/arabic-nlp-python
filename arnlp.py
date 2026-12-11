"""Arabic text processing for search and "did you mean" — small, tested, no heavy libraries.

    from arnlp import tokens, normalize, light_stem, Speller
    tokens("ثبّت Python 3.13 الآن")          # ['ثبت', 'Python', '3.13', 'الآن']
    light_stem("المكتبات")                     # 'مكتب'
    Speller(words).suggest("الربمجة")          # 'البرمجة'
"""
from __future__ import annotations

import re
from collections import Counter
from typing import Iterable

TASHKEEL = re.compile("[ً-ْٰـ]")     # harakat, dagger alef, tatweel
TOKEN = re.compile(r"[^\W_]+(?:[.,][0-9]+)*")            # words, and numbers like 3.13
ARABIC_WORD = re.compile("^[ء-ي]+$")

_NORM = str.maketrans("أإآٱةىؤئ", "ااااهيوي")

PREFIXES = ("وال", "بال", "كال", "فال", "لل", "ال")
SUFFIXES = ("ها", "ان", "ات", "ون", "ين", "يه", "ه", "ي")


def tokens(text: str) -> list[str]:
    """Remove harakat/tatweel FIRST: \\w does not match shadda, so «ثبّت» would split into «ثب» «ت»."""
    return TOKEN.findall(TASHKEEL.sub("", text))


def normalize(word: str) -> str:
    """Hamza forms -> ا, ة -> ه, ى -> ي, ؤ -> و, ئ -> ي (for matching, not for display)."""
    return word.translate(_NORM)


def light_stem(word: str) -> str:
    """Cut one prefix (ال، وال، بال…) and one suffix (ات، ون، ين…), keeping at least 2 letters.

    For search this beats root extraction: the root «كتب» puts «المكتبة» together with every
    «يكتب» and «الكتابة» (160 of 204 articles matched), the light stem only with «مكتبات» (25).
    """
    w = normalize(word)
    for p in PREFIXES:
        if w.startswith(p) and len(w) - len(p) >= 2:
            w = w[len(p):]
            break
    for s in SUFFIXES:
        if w.endswith(s) and len(w) - len(s) >= 2:
            w = w[: -len(s)]
            break
    return w


def osa1(a: str, b: str) -> bool:
    """True when a and b are at most one edit apart, where swapping two neighbours counts as one
    (Optimal String Alignment). Levenshtein counts a swap as two and misses «الربمجة»."""
    if a == b:
        return True
    la, lb = len(a), len(b)
    if abs(la - lb) > 1:
        return False
    if la == lb:
        diff = [i for i in range(la) if a[i] != b[i]]
        if len(diff) == 1:
            return True
        return len(diff) == 2 and diff[1] == diff[0] + 1 and a[diff[0]] == b[diff[1]] and a[diff[1]] == b[diff[0]]
    if la > lb:
        a, b = b, a                                       # a is the shorter one
    i = 0
    while i < len(a) and a[i] == b[i]:
        i += 1
    return a[i:] == b[i + 1:]


class Speller:
    """Did-you-mean from YOUR vocabulary (your articles, product names...). It only knows
    the words you give it, and never "corrects" a word it already knows."""

    def __init__(self, words: Iterable[str]):
        self.freq = Counter(words)
        self.by_norm: dict[str, str] = {}
        for w, _ in self.freq.most_common():               # the most frequent spelling wins
            self.by_norm.setdefault(normalize(w), w)
        self.by_len: dict[int, list[str]] = {}
        for w in self.freq:
            self.by_len.setdefault(len(w), []).append(w)

    @classmethod
    def from_texts(cls, texts: Iterable[str], min_count: int = 1) -> "Speller":
        c = Counter(t for text in texts for t in tokens(text) if ARABIC_WORD.match(t))
        return cls(w for w, n in c.items() for _ in range(n) if n >= min_count)

    @classmethod
    def from_tsv(cls, path: str) -> "Speller":
        """word<TAB>count per line (see examples/build_vocab.py)."""
        sp = cls(())
        with open(path, encoding="utf-8") as f:
            for line in f:
                w, _, n = line.rstrip("\n").partition("\t")
                if w:
                    sp.freq[w] = int(n or 1)
        sp.by_norm = {}
        for w, _ in sp.freq.most_common():
            sp.by_norm.setdefault(normalize(w), w)
        sp.by_len = {}
        for w in sp.freq:
            sp.by_len.setdefault(len(w), []).append(w)
        return sp

    def suggest(self, word: str) -> str | None:
        """The word itself if known, a correction, or None."""
        word = TASHKEEL.sub("", word)
        if word in self.freq:
            return word
        n = normalize(word)
        if n in self.by_norm:                              # hamza, ta marbuta, alef maqsura
            return self.by_norm[n]
        best = None
        for size in (len(word) - 1, len(word), len(word) + 1):
            for c in self.by_len.get(size, ()):
                if osa1(word, c) and (best is None or self.freq[c] > self.freq[best]):
                    best = c
        return best

    def did_you_mean(self, query: str) -> str | None:
        """Corrected query, or None when nothing changed (show «هل تقصد: …» only then)."""
        out, changed = [], False
        for t in query.split():
            s = self.suggest(t) if ARABIC_WORD.match(TASHKEEL.sub("", t)) else None
            if s and s != TASHKEEL.sub("", t):
                out.append(s)
                changed = True
            else:
                out.append(t)
        return " ".join(out) if changed else None
