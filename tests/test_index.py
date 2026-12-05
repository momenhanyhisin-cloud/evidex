import math
import unittest

from evidex.index import InvertedIndex, build_index


def toy_index():
    return build_index([("d1", "alpha beta alpha"), ("d2", "beta gamma")], tokenizer="word")


class BuildTests(unittest.TestCase):
    def test_basic_stats(self):
        idx = toy_index()
        self.assertEqual(idx.n_docs, 2)
        self.assertEqual(idx.terms, 3)
        self.assertEqual(idx.avgdl, 2.5)

    def test_df_counts_documents_not_occurrences(self):
        idx = toy_index()
        self.assertEqual(idx.df("alpha"), 1)
        self.assertEqual(idx.df("beta"), 2)

    def test_tf(self):
        idx = toy_index()
        self.assertEqual(idx.tf("alpha", 0), 2)
        self.assertEqual(idx.tf("alpha", 1), 0)

    def test_duplicate_doc_id_rejected(self):
        idx = InvertedIndex("word")
        idx.add("d1", "alpha")
        with self.assertRaises(ValueError):
            idx.add("d1", "beta")

    def test_unknown_term_has_no_postings(self):
        idx = toy_index()
        self.assertEqual(idx.df("zzz"), 0)
        self.assertEqual(idx.tf("zzz", 0), 0)

    def test_empty_index_avgdl_is_zero(self):
        idx = InvertedIndex("word")
        self.assertEqual(idx.n_docs, 0)
        self.assertEqual(idx.avgdl, 0.0)

    def test_doc_index_lookup(self):
        idx = toy_index()
        self.assertEqual(idx.doc_index("d2"), 1)
        with self.assertRaises(KeyError):
            idx.doc_index("missing")

    def test_punctuation_only_document(self):
        idx = build_index([("p1", "、、。")], tokenizer="char_bigrams")
        self.assertEqual(idx.doc_len, [0])
        self.assertEqual(idx.terms, 0)

    def test_nfkc_variants_share_postings(self):
        idx = build_index([("a", "ＡＩ"), ("b", "ai")], tokenizer="char_bigrams")
        self.assertEqual(idx.df("ai"), 2)

    def test_char_bigram_single_char_document_is_searchable(self):
        idx = build_index([("s", "あ")], tokenizer="char_bigrams")
        self.assertEqual(idx.df("あ"), 1)


class AverageLengthTests(unittest.TestCase):
    def test_avgdl_updates_after_new_document(self):
        idx = InvertedIndex("word")
        idx.add("d1", "a b")
        self.assertEqual(idx.avgdl, 2.0)
        idx.add("d2", "a b c d")
        self.assertEqual(idx.avgdl, 3.0)
        self.assertTrue(math.isclose(idx.avgdl, 3.0))


if __name__ == "__main__":
    unittest.main()
