"""Tests for the twelve interpretable features.

Every feature gets at least one hand-computable case. If a number here changes,
the docstring in features.py has to change with it.
"""

import unittest

from evidex import features as F
from evidex import text as T


class TestNumMatch(unittest.TestCase):
    def test_identical_numbers(self):
        self.assertEqual(F.num_match("2020", "2020"), 1.0)

    def test_no_numbers(self):
        self.assertEqual(F.num_match("no digits here", "still none"), 0.0)

    def test_partial_overlap(self):
        # {2020} ∩ {2020, 5} = 1 ; union = 2 -> 0.5
        self.assertAlmostEqual(F.num_match("2020 5", "2020"), 0.5)

    def test_chinese_numeral(self):
        self.assertEqual(F.num_match("十二所高校", "十二所高校"), 1.0)


class TestNumConflict(unittest.TestCase):
    def test_disjoint_numbers_conflict(self):
        self.assertEqual(F.num_conflict("2020", "2023"), 1.0)

    def test_same_value(self):
        self.assertEqual(F.num_conflict("2020", "2020"), 0.0)

    def test_extra_number_is_not_conflict(self):
        # the shared value survives; the sentence simply adds one
        self.assertEqual(F.num_conflict("2020", "2020 2023"), 0.0)

    def test_reordering_is_not_conflict(self):
        # value sets are identical, only the order differs
        self.assertEqual(F.num_conflict("2020 2023", "2023 2020"), 0.0)

    def test_one_side_without_numbers(self):
        self.assertEqual(F.num_conflict("no digits", "2023"), 0.0)


class TestNegDiff(unittest.TestCase):
    def test_claim_negated(self):
        self.assertEqual(F.neg_diff("这不是结果", "这是结果"), 1)

    def test_sentence_negated(self):
        self.assertEqual(F.neg_diff("这是结果", "这不是结果"), -1)

    def test_neither(self):
        self.assertEqual(F.neg_diff("结果稳定", "结果稳定"), 0)

    def test_lexicalised_bu_is_not_a_cue(self):
        # 不同 means "different"; it does not negate anything
        self.assertEqual(F.neg_diff("结果不同", "结果一样"), 0)

    def test_english_cue_is_a_whole_word(self):
        # "not" inside "notable" must not count
        self.assertEqual(F.neg_diff("a notable result", "a result"), 0)

    def test_japanese_cue(self):
        self.assertEqual(F.neg_diff("方針は存在しない。", "方針は存在する。"), 1)


class TestQuantDiff(unittest.TestCase):
    def test_all_vs_some(self):
        self.assertEqual(F.quant_diff("所有学生", "部分学生"), 2)

    def test_missing_quantifier_is_neutral(self):
        self.assertEqual(F.quant_diff("学生参与", "部分学生"), 0)

    def test_most_vs_some(self):
        self.assertEqual(F.quant_diff("多数教师", "部分教师"), 1)

    def test_japanese_quantifier(self):
        self.assertEqual(F.quant_diff("すべての大学", "一部の大学"), 2)


class TestEntityOverlap(unittest.TestCase):
    def test_entity_present(self):
        self.assertEqual(F.entity_overlap("Tokyo framework", "the Tokyo framework was issued"), 1.0)

    def test_entity_absent(self):
        self.assertEqual(F.entity_overlap("Beijing plan", "Tokyo framework"), 0.0)

    def test_no_entity(self):
        self.assertEqual(F.entity_overlap("2020", "2020"), 0.0)

    def test_chinese_org_name(self):
        self.assertEqual(F.entity_overlap("郑州大学", "郑州大学发布指南"), 1.0)

    def test_numeric_description_is_not_an_entity(self):
        self.assertEqual(T.extract_entities("一项针对十二所高校的调查"), [])


class TestEntityConflict(unittest.TestCase):
    def test_different_entities(self):
        self.assertEqual(F.entity_conflict("Tokyo framework", "Beijing plan was issued"), 1.0)

    def test_shared_entity(self):
        self.assertEqual(F.entity_conflict("Tokyo framework", "Tokyo plan"), 0.0)

    def test_claim_without_entity(self):
        self.assertEqual(F.entity_conflict("2020", "Tokyo plan"), 0.0)


class TestCausalDiff(unittest.TestCase):
    def test_claim_only(self):
        self.assertEqual(F.causal_diff("因为A所以B", "A与B同时出现"), 1)

    def test_sentence_only(self):
        self.assertEqual(F.causal_diff("A与B同时出现", "因为A所以B"), 2)

    def test_both_same(self):
        self.assertEqual(F.causal_diff("因为A", "由于B"), 0)


class TestModalDiff(unittest.TestCase):
    def test_must_vs_may(self):
        self.assertEqual(F.modal_diff("必须提交", "可以提交"), 2)

    def test_missing_is_neutral(self):
        self.assertEqual(F.modal_diff("提交作业", "可以提交"), 0)

    def test_should_vs_must(self):
        self.assertEqual(F.modal_diff("应该提交", "必须提交"), -1)


class TestParaDistance(unittest.TestCase):
    def test_same_paragraph(self):
        ctx = {"claim_doc": "d1", "sent_doc": "d1", "claim_para": 1, "sent_para": 1}
        self.assertEqual(F.para_distance("a", "b", ctx), 0)

    def test_same_doc_other_paragraph(self):
        ctx = {"claim_doc": "d1", "sent_doc": "d1", "claim_para": 1, "sent_para": 2}
        self.assertEqual(F.para_distance("a", "b", ctx), 1)

    def test_cross_document(self):
        ctx = {"claim_doc": "d1", "sent_doc": "d2", "claim_para": 1, "sent_para": 1}
        self.assertEqual(F.para_distance("a", "b", ctx), 2)

    def test_missing_structure_is_unknown_not_adjacent(self):
        self.assertEqual(F.para_distance("a", "b"), 1)

    def test_missing_paragraph_numbers(self):
        self.assertEqual(F.para_distance("a", "b", {"claim_doc": "d1", "sent_doc": "d1"}), 1)


class TestLenNorm(unittest.TestCase):
    def test_hand_calculated(self):
        self.assertAlmostEqual(F.len_norm("q", "abcdefghij", {"avg_sentence_len": 5}), 2.0)

    def test_default_average(self):
        self.assertAlmostEqual(F.len_norm("q", "abcd"), 0.2)

    def test_zero_average_falls_back(self):
        self.assertAlmostEqual(F.len_norm("q", "abcd", {"avg_sentence_len": 0}), 0.2)


class TestBm25Norm(unittest.TestCase):
    def test_ratio(self):
        self.assertAlmostEqual(F.bm25_norm("q", "s", {"bm25_raw": 5, "bm25_max": 10}), 0.5)

    def test_missing_context(self):
        self.assertEqual(F.bm25_norm("q", "s"), 0.0)

    def test_zero_max(self):
        self.assertEqual(F.bm25_norm("q", "s", {"bm25_raw": 0, "bm25_max": 0}), 0.0)


class TestTimeConflict(unittest.TestCase):
    def test_year_conflict(self):
        self.assertEqual(F.time_conflict("2020", "2023"), 1.0)

    def test_future_vs_past(self):
        self.assertEqual(F.time_conflict("该政策将实施", "该政策已经实施"), 1.0)

    def test_consistent(self):
        self.assertEqual(F.time_conflict("2020 年", "2020 年"), 0.0)


class TestRegistry(unittest.TestCase):
    def test_names_match_registry(self):
        self.assertEqual(len(F.REGISTRY), 12)
        self.assertEqual(len(F.FEATURE_NAMES), 12)
        self.assertEqual([f.__name__ for f in F.REGISTRY], F.FEATURE_NAMES)

    def test_extract_returns_all_features(self):
        vec = F.extract("claim", "sentence")
        self.assertEqual(set(vec), set(F.FEATURE_NAMES))
        self.assertTrue(all(isinstance(v, float) for v in vec.values()))

    def test_as_vector_matches_names_order(self):
        vec = F.as_vector("2020 所有学生", "2023 部分学生")
        self.assertEqual(vec, [F.extract("2020 所有学生", "2023 部分学生")[n] for n in F.FEATURE_NAMES])

    def test_no_leakage_from_metadata(self):
        """Passing label/generator through ctx must not change any feature."""
        base = F.extract("2020 所有学生", "2023 部分学生",
                         {"avg_sentence_len": 10, "bm25_raw": 2, "bm25_max": 4})
        noisy = F.extract("2020 所有学生", "2023 部分学生",
                          {"avg_sentence_len": 10, "bm25_raw": 2, "bm25_max": 4,
                           "label": "CONTRADICT", "generator": "number"})
        self.assertEqual(base, noisy)


class TestLanguageDetection(unittest.TestCase):
    def test_kana_is_japanese(self):
        self.assertEqual(T.detect_lang("大学の指針"), "ja")

    def test_han_only_is_chinese(self):
        self.assertEqual(T.detect_lang("大学的指南"), "zh")

    def test_latin_is_english(self):
        self.assertEqual(T.detect_lang("a guideline"), "en")


if __name__ == "__main__":
    unittest.main()
