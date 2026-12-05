"""Tests for span localisation.

The point of these tests is that a span must be checkable by a human: offsets
must slice the original string, a span must not be empty when terms match, and
a claim with nothing in common must return None instead of a wide guess.
"""

import unittest

from evidex import spans


SENT_EN = "On Japanese text the new model's error rate fell to 12%, a large gain."
CLAIM_EN = "The model's error rate fell to 30% on Japanese text."


class TestUnits(unittest.TestCase):
    def test_latin_run_is_one_unit(self):
        u = spans.units("error rate")
        self.assertEqual([x.text for x in u], ["error", "rate"])
        self.assertEqual((u[0].start, u[0].end), (0, 5))

    def test_cjk_run_becomes_overlapping_bigrams(self):
        u = spans.units("\u751f\u6210AI")
        # two CJK chars -> one bigram, then AI as its own run
        self.assertEqual([x.text for x in u], ["\u751f\u6210", "AI"])

    def test_bigram_offsets_cover_both_characters(self):
        u = spans.units("\u6771\u4eac\u90fd")
        self.assertEqual([(x.start, x.end) for x in u], [(0, 2), (1, 3)])

    def test_single_cjk_character_kept(self):
        self.assertEqual([x.text for x in spans.units("\u770c")], ["\u770c"])

    def test_type_error_on_non_str(self):
        with self.assertRaises(TypeError):
            spans.units(None)


class TestContentKeys(unittest.TestCase):
    def test_stopwords_and_punctuation_dropped(self):
        keys = spans.content_keys("The error rate of the model is high.")
        for junk in ("the", "of", "is"):
            self.assertNotIn(junk, keys)
        self.assertIn("error", keys)

    def test_numbers_kept_even_when_single_digit(self):
        self.assertIn("3", spans.content_keys("accuracy was 3 points up"))

    def test_hiragana_only_unit_dropped(self):
        keys = spans.content_keys("\u3044\u308b")
        self.assertEqual(keys, [])

    def test_deduplicated_in_order(self):
        self.assertEqual(spans.content_keys("rate rate model"), ["rate", "model"])


class TestLocate(unittest.TestCase):
    def test_offsets_slice_original_string(self):
        s = spans.locate(CLAIM_EN, SENT_EN)
        self.assertIsNotNone(s)
        self.assertEqual(SENT_EN[s.start : s.end], s.text)

    def test_span_is_short_enough_to_cite(self):
        s = spans.locate(CLAIM_EN, SENT_EN)
        self.assertLess(len(s.text), len(SENT_EN))

    def test_number_missing_from_span_is_reported(self):
        s = spans.locate(CLAIM_EN, SENT_EN)
        self.assertIn("30", s.missing)
        self.assertGreater(s.coverage, 0.5)

    def test_nothing_in_common_returns_none(self):
        self.assertIsNone(spans.locate("banana", "the retriever uses BM25"))

    def test_claim_made_only_of_stopwords_returns_none(self):
        self.assertIsNone(spans.locate("the of and", SENT_EN))

    def test_japanese_claim_locates_kanji_content(self):
        s = spans.locate("\u751f\u6210AI\u306e\u5229\u7528\u304c\u9032\u3093\u3067\u3044\u308b",
                         "\u3053\u306e\u8abf\u67fb\u3067\u306f\u3001\u5927\u5b66\u3067\u306e\u751f\u6210AI\u306e\u5229\u7528\u304c\u6025\u901f\u306b\u9032\u3093\u3067\u3044\u308b\u3002")
        self.assertIn("\u751f\u6210", s.matched)
        self.assertGreaterEqual(s.coverage, 0.8)

    def test_window_tightens_when_matches_are_adjacent(self):
        s = spans.locate("quantifier scope", "we study quantifier scope here")
        self.assertEqual(s.text, "quantifier scope")

    def test_threshold_is_validated(self):
        with self.assertRaises(ValueError):
            spans.locate("a b", "a b", min_coverage=1.5)

    def test_high_threshold_can_reject_a_partial_match(self):
        self.assertIsNone(spans.locate(CLAIM_EN, SENT_EN, min_coverage=1.0))

    def test_gaps_count_units_that_match_nothing(self):
        s = spans.locate("error rate", "the error and a wide rate")
        self.assertGreater(s.gaps, 0)


class TestNumericDivergence(unittest.TestCase):
    def test_conflicting_numbers_paired(self):
        self.assertEqual(spans.numeric_divergence(CLAIM_EN, SENT_EN), [("30", "12")])

    def test_same_numbers_give_nothing(self):
        self.assertEqual(spans.numeric_divergence("fell 30%", "dropped 30%"), [])

    def test_number_on_both_sides_is_not_reported(self):
        # 3 appears on both sides; only the extra 5 on the right has no partner
        self.assertEqual(spans.numeric_divergence("grew 3x", "3x with 5 seeds"), [])


class TestCite(unittest.TestCase):
    def test_citation_contains_offsets_and_text(self):
        s = spans.locate(CLAIM_EN, SENT_EN)
        line = spans.cite("arxiv:2211.04715v1", "s3", s)
        self.assertIn("arxiv:2211.04715v1", line)
        self.assertIn(f"{s.start}-{s.end}", line)
        self.assertIn(s.text, line)

    def test_missing_span_says_so(self):
        self.assertIn("no span", spans.cite("d1", "s1", None))


if __name__ == "__main__":
    unittest.main()
