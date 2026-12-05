import math
import unittest

from evidex.bm25 import BM25, search
from evidex.index import build_index

IDF = math.log(2.0)
NUM = 2 * (1.2 + 1)
DEN = 2 + 1.2 * (1 - 0.75 + 0.75 * 3 / 2.5)  # 3.38
EXPECTED = IDF * NUM / DEN  # ≈ 0.9023


def toy():
    return build_index([("d1", "alpha beta alpha"), ("d2", "beta gamma")], tokenizer="word")


class IdfTests(unittest.TestCase):
    def test_idf_matches_definition(self):
        idx = toy()
        n, df = idx.n_docs, idx.df("alpha")
        expected = math.log(1 + (n - df + 0.5) / (df + 0.5))
        self.assertAlmostEqual(BM25(idx).idf("alpha"), expected, places=12)

    def test_idf_positive_and_decreasing_in_df(self):
        idx = build_index([("a", "x"), ("b", "x"), ("c", "y")], tokenizer="word")
        bm = BM25(idx)
        self.assertGreater(bm.idf("y"), 0)
        self.assertGreater(bm.idf("y"), bm.idf("x"))

    def test_idf_zero_for_unseen_term(self):
        self.assertEqual(BM25(toy()).idf("zzz"), 0.0)


class ScoreTests(unittest.TestCase):
    def test_hand_computed_score(self):
        hits = BM25(toy()).search("alpha", k=10)
        self.assertEqual(len(hits), 1)
        self.assertAlmostEqual(hits[0].score, EXPECTED, places=9)

    def test_b_zero_removes_length_normalisation(self):
        idx = toy()
        hit = BM25(idx, k1=1.2, b=0.0).search("alpha")[0]
        self.assertAlmostEqual(hit.score, IDF * (2 * 2.2) / (2 + 1.2), places=12)
        self.assertAlmostEqual(hit.score, IDF * 1.375, places=12)

    def test_k1_zero_collapses_to_idf(self):
        hit = BM25(toy(), k1=0.0).search("alpha")[0]
        self.assertAlmostEqual(hit.score, IDF, places=12)

    def test_unseen_query_term_scores_nothing(self):
        self.assertEqual(BM25(toy()).search("zzz"), [])

    def test_empty_query_returns_nothing(self):
        self.assertEqual(BM25(toy()).search("   "), [])

    def test_repeated_query_term_does_not_multiply(self):
        bm = BM25(toy())
        once = bm.search("alpha")[0].score
        twice = bm.search("alpha alpha")[0].score
        self.assertAlmostEqual(once, twice, places=12)

    def test_keep_duplicates_doubles_contribution(self):
        bm = BM25(toy(), dedupe_query=False)
        once = bm.search("alpha")[0].score
        twice = bm.search("alpha alpha")[0].score
        self.assertAlmostEqual(twice, 2 * once, places=12)

    def test_ranking_is_deterministic_on_ties(self):
        idx = build_index([("b", "same"), ("a", "same")], tokenizer="word")
        hits = BM25(idx).search("same", k=5)
        self.assertEqual([h.doc_id for h in hits], ["a", "b"])

    def test_top_k_is_respected(self):
        idx = build_index([(f"d{i}", "same") for i in range(5)], tokenizer="word")
        self.assertEqual(len(search(idx, "same", k=3)), 3)

    def test_long_document_is_penalised(self):
        idx = build_index([("short", "term"), ("long", "term " + "pad " * 30)], tokenizer="word")
        hits = BM25(idx).search("term")
        self.assertEqual(hits[0].doc_id, "short")

    def test_invalid_parameters_rejected(self):
        idx = toy()
        with self.assertRaises(ValueError):
            BM25(idx, k1=-1)
        with self.assertRaises(ValueError):
            BM25(idx, b=1.5)
        with self.assertRaises(ValueError):
            BM25(idx).search("alpha", k=0)


class AuditTrailTests(unittest.TestCase):
    def test_multi_term_score_equals_sum_of_contributions(self):
        hits = BM25(toy()).search("alpha beta", k=5, explain=True)
        for hit in hits:
            self.assertAlmostEqual(sum(hit.contributions.values()), hit.score, places=5)

    def test_explain_total_matches_search_score(self):
        bm = BM25(toy())
        score = {h.doc_id: h.score for h in bm.search("alpha beta")}
        for doc_id, expected in score.items():
            self.assertAlmostEqual(bm.explain("alpha beta", doc_id)["score"], expected, places=5)

    def test_explain_reports_tf_and_df(self):
        bm = BM25(toy())
        expl = bm.explain("alpha", "d1")
        row = next(r for r in expl["terms"] if r["term"] == "alpha")
        self.assertEqual((row["tf"], row["df"]), (2, 1))


if __name__ == "__main__":
    unittest.main()
