"""Tests for controlled perturbation and set construction.

Two families of assertions matter here: the generator must change what it says
it changes, and it must not touch anything else. The second family is the one
that caught real defects (is inside This, some inside something, 一部 -> 所有
inside a Japanese sentence).
"""

import json
import random
import unittest
from pathlib import Path

from evidex import synth, text as T

CORPUS_PATH = Path(__file__).resolve().parent.parent / "data" / "corpus.sample.jsonl"


def load_corpus():
    path = CORPUS_PATH
    rows = []
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


class TestNumberPerturbation(unittest.TestCase):
    def test_arabic_changes_value(self):
        rng = random.Random(1)
        out = synth.perturb_number("The framework was issued in 2024.", rng)
        self.assertIsNotNone(out)
        self.assertNotEqual(T.extract_numbers(out), T.extract_numbers("The framework was issued in 2024."))

    def test_decimal_keeps_precision(self):
        out = synth.number_variants("The AUC was 0.93 on the held-out set.")
        self.assertTrue(out)
        for text in out:
            self.assertRegex(text, r"0\.\d{2}")

    def test_chinese_numeral_changes_value(self):
        out = synth.number_variants("一项针对十二所高校的调查。")
        self.assertTrue(out)
        self.assertTrue(all("十二" not in t for t in out))

    def test_no_number_returns_none(self):
        self.assertIsNone(synth.perturb_number("没有数字的句子。", random.Random(3)))


class TestNegation(unittest.TestCase):
    def test_chinese_pair(self):
        out = synth.insert_negation("该校允许使用生成式工具。", random.Random(4))
        self.assertIn("不允许", out)
        self.assertGreater(T.count_negations(out), T.count_negations("该校允许使用生成式工具。"))

    def test_chinese_pairs_avoid_shi_inside_words(self):
        # 是 is not in the pair table precisely because of 但是 / 于是
        variants = synth.negation_variants("但是结果不同。")
        self.assertFalse(any("不但是" in v for v in variants))

    def test_english_word_boundary(self):
        # "is" must not be replaced inside "This"
        variants = synth.negation_variants("This is a policy.")
        self.assertTrue(any("is not" in v for v in variants))
        self.assertFalse(any("Thnot" in v for v in variants))

    def test_english_fallback_capitalisation(self):
        out = synth.insert_negation("Researchers recommend caution.", random.Random(5))
        self.assertTrue(out.startswith("It is not the case that researchers"))

    def test_japanese_predicate_whole_form(self):
        variants = synth.negation_variants("方針を明記している。")
        self.assertTrue(variants)
        self.assertTrue(all("していない" in v for v in variants))

    def test_japanese_never_gets_a_chinese_prefix(self):
        variants = synth.negation_variants("調査は2019年に実施した。")
        self.assertTrue(variants)
        self.assertFalse(any(v.startswith("并非") for v in variants))


class TestQuantifier(unittest.TestCase):
    def test_some_widened(self):
        out = synth.drop_quantifier("部分大学发布了指南。", random.Random(6))
        self.assertTrue("所有" in out or "多数" in out)

    def test_english_some_widened(self):
        out = synth.drop_quantifier("some universities published guidance.", random.Random(7))
        self.assertTrue(out.startswith("all") or out.startswith("most"))

    def test_no_quantifier_returns_none(self):
        self.assertIsNone(synth.drop_quantifier("大学发布了指南。", random.Random(8)))

    def test_restrictive_frame_is_skipped(self):
        self.assertEqual(synth.quantifier_variants("只有少数高校发布了指南。"), [])
        self.assertEqual(synth.quantifier_variants("Only some of the 8 corpora were usable."), [])

    def test_adverb_after_quantifier_is_skipped(self):
        # 多数尚未发布: the quantifier modifies a predicate, widening breaks it
        self.assertEqual(synth.quantifier_variants("其中多数尚未发布指南。"), [])

    def test_japanese_keeps_only_guard(self):
        self.assertEqual(synth.quantifier_variants("一部の大学だけが指針を出した。"), [])

    def test_japanese_never_gains_a_chinese_quantifier(self):
        variants = synth.quantifier_variants("一部の大学が指針を出した。")
        self.assertTrue(variants)
        self.assertFalse(any("所有" in v for v in variants))

    def test_english_needs_a_noun_phrase(self):
        # "most replaced part" has no plural noun after the quantifier
        self.assertEqual(synth.quantifier_variants("most replaced part of their hours."), [])
        self.assertTrue(synth.quantifier_variants("most of the programmes changed."))


class TestParaphrase(unittest.TestCase):
    def test_preserves_numbers_and_entities(self):
        src = "一项针对十二所高校的调查显示，其中多数尚未发布统一的使用指南。"
        out = synth.paraphrase(src, random.Random(9))
        self.assertIsNotNone(out)
        self.assertEqual(sorted(T.extract_numbers(out)), sorted(T.extract_numbers(src)))
        for ent in T.extract_entities(src):
            self.assertIn(ent, T.normalize(out))

    def test_returns_none_when_no_synonym(self):
        self.assertIsNone(synth.paraphrase("无可用同义词。", random.Random(10)))

    def test_japanese_pair_keeps_inflection(self):
        variants = synth.paraphrase_variants("二つの集団を比較した。")
        self.assertTrue(variants)
        self.assertTrue(all("比べた" in v for v in variants))
        self.assertFalse(any("比べした" in v for v in variants))


class TestChineseNumeral(unittest.TestCase):
    def test_small(self):
        self.assertEqual(synth.int_to_cn(7), "七")

    def test_teen(self):
        self.assertEqual(synth.int_to_cn(12), "十二")

    def test_tens(self):
        self.assertEqual(synth.int_to_cn(20), "二十")

    def test_twenty_five(self):
        self.assertEqual(synth.int_to_cn(25), "二十五")


class TestBuildPairs(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.corpus = load_corpus()

    def test_deterministic(self):
        a, _ = synth.build_pairs(self.corpus, 5, 20261205)
        b, _ = synth.build_pairs(self.corpus, 5, 20261205)
        self.assertEqual(a, b)

    def test_seed_changes_output(self):
        a, _ = synth.build_pairs(self.corpus, 5, 1)
        b, _ = synth.build_pairs(self.corpus, 5, 2)
        self.assertNotEqual(a, b)

    def test_balanced_per_generator_when_available(self):
        pairs, stats = synth.build_pairs(self.corpus, 5, 20261205)
        self.assertEqual(stats["produced"], {g: 5 for g in synth.GENERATORS})

    def test_label_counts(self):
        pairs, _ = synth.build_pairs(self.corpus, 5, 20261205)
        dist = synth.label_distribution(pairs)
        self.assertEqual(dist["CONTRADICT"], 15)
        self.assertEqual(dist["SUPPORT"], 5)
        self.assertEqual(dist["INSUFFICIENT"], 5)
        self.assertEqual(dist["IRRELEVANT"], 5)

    def test_every_label_present(self):
        pairs, _ = synth.build_pairs(self.corpus, 3, 7)
        self.assertEqual(set(synth.label_distribution(pairs)), set(synth.LABELS))

    def test_ids_unique(self):
        pairs, _ = synth.build_pairs(self.corpus, 5, 3)
        ids = [p["pair_id"] for p in pairs]
        self.assertEqual(len(ids), len(set(ids)))

    def test_no_duplicates_by_default(self):
        pairs, stats = synth.build_pairs(self.corpus, 100, 20261205)
        self.assertEqual(synth.duplicate_rate(pairs), 0.0)
        self.assertEqual(stats["duplicates_kept"], 0)
        self.assertGreater(stats["shortfall"], 0)

    def test_duplicates_only_when_requested(self):
        pairs, stats = synth.build_pairs(self.corpus, 100, 20261205, allow_duplicates=True)
        self.assertGreater(stats["duplicates_kept"], 0)
        self.assertTrue(any(p.get("is_duplicate") for p in pairs))

    def test_irrelevant_pairs_share_a_language(self):
        pairs, _ = synth.build_pairs(self.corpus, 20, 20261205)
        for p in pairs:
            if p["generator"] == "irrelevant":
                self.assertEqual(T.detect_lang(p["claim"]), T.detect_lang(p["sentence"]))

    def test_claim_never_equals_sentence(self):
        pairs, _ = synth.build_pairs(self.corpus, 100, 20261205)
        for p in pairs:
            self.assertNotEqual(p["claim"].strip(), p["sentence"].strip())

    def test_labels_follow_generators(self):
        pairs, _ = synth.build_pairs(self.corpus, 5, 20261205)
        expected = {"number": "CONTRADICT", "negation": "CONTRADICT", "quantifier": "CONTRADICT",
                    "paraphrase": "SUPPORT", "irrelevant": "IRRELEVANT", "background": "INSUFFICIENT"}
        for p in pairs:
            self.assertEqual(p["label"], expected[p["generator"]])

    def test_empty_corpus_raises(self):
        with self.assertRaises(ValueError):
            synth.build_pairs([{"doc_id": "d", "role": "bg", "text": "背景。"}], 1, 1)


if __name__ == "__main__":
    unittest.main()
