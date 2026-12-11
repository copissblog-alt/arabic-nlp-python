#!/usr/bin/env python3
"""Build the speller vocabulary from your own content.

    python3 examples/build_vocab.py posts/*.txt > vocab.tsv
    # or from WordPress:  wp post list --post_status=publish --field=post_content > all.txt
"""
import sys
from collections import Counter
sys.path.insert(0, __file__.rsplit("/", 2)[0])
from arnlp import ARABIC_WORD, tokens  # noqa: E402

c = Counter()
for path in sys.argv[1:]:
    with open(path, encoding="utf-8") as f:
        c.update(t for t in tokens(f.read()) if ARABIC_WORD.match(t))
for w, n in c.most_common():
    if n >= 2:                      # words seen once are often typos themselves
        print(f"{w}\t{n}")
