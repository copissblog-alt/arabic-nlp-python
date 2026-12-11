import os
import sys
import unittest

HERE = os.path.dirname(__file__)
sys.path.insert(0, os.path.join(HERE, ".."))
from arnlp import Speller, light_stem, normalize, osa1, tokens  # noqa: E402

SP = Speller.from_tsv(os.path.join(HERE, "vocab.tsv"))   # 6000 most frequent words of 204 Arabic tech articles


class Tokens(unittest.TestCase):
    def test_shadda_and_numbers(self):
        self.assertEqual(tokens("ثبّت Python 3.13 الآن، والنتيجةُ مذهلةٌ!"),
                         ["ثبت", "Python", "3.13", "الآن", "والنتيجة", "مذهلة"])

    def test_tatweel(self):
        self.assertEqual(tokens("البيـــانات"), ["البيانات"])

    def test_plain_w_splits_shadda(self):
        import re
        self.assertEqual(re.findall(r"\w+", "ثبّت"), ["ثب", "ت"])      # why tokens() exists


class Stem(unittest.TestCase):
    def test_light_stem(self):
        for w, s in [("المكتبات", "مكتب"), ("مكتبة", "مكتب"), ("والملفات", "ملف"), ("المبرمجين", "مبرمج"),
                     ("البرمجة", "برمج"), ("السيرفرات", "سيرفر"), ("الكود", "كود")]:
            self.assertEqual(light_stem(w), s, w)

    def test_normalize(self):
        self.assertEqual(normalize("إنشاء مسؤولية على"), "انشاء مسووليه علي")


class Spell(unittest.TestCase):
    CASES = [("اساسي", "أساسي"), ("انشاء", "إنشاء"), ("اذا", "إذا"), ("الامان", "الأمان"), ("الاسئله", "الأسئلة"),
             ("قاعده", "قاعدة"), ("البرمجه", "البرمجة"), ("الي", "إلى"), ("صفحه", "صفحة"), ("مكتبه", "مكتبة"),
             ("الربمجة", "البرمجة"), ("السيرفات", "السيرفرات"), ("الصريبة", "الضريبة"), ("الملفاات", "الملفات"),
             ("التثبيث", "التثبيت"), ("الاتصل", "الاتصال"), ("الكوود", "الكود")]

    def test_17_fixes(self):
        for w, want in self.CASES:
            self.assertEqual(SP.suggest(w), want, w)

    def test_known_words_untouched(self):
        self.assertEqual(SP.suggest("علي"), "علي")               # a real name too: never "corrected"
        self.assertEqual(SP.did_you_mean("البرمجة بلغة"), None)

    def test_did_you_mean(self):
        self.assertEqual(SP.did_you_mean("انشاء قاعده بيانات"), "إنشاء قاعدة بيانات")

    def test_osa(self):
        self.assertTrue(osa1("الربمجة", "البرمجة"))              # swap = one edit
        self.assertTrue(osa1("الكوود", "الكود"))
        self.assertFalse(osa1("abcd", "badc"))


if __name__ == "__main__":
    unittest.main()
