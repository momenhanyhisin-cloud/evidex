import json
import tempfile
import unittest
from pathlib import Path

from evidex.bm25 import BM25
from evidex.index import InvertedIndex, build_index


class RoundTripTests(unittest.TestCase):
    def setUp(self):
        self.index = build_index(
            [("d1", "alpha beta alpha"), ("d2", "beta gamma"), ("d3", "日本語の索引")],
            tokenizer="char_bigrams",
        )

    def test_dict_roundtrip_preserves_index(self):
        clone = InvertedIndex.from_dict(self.index.to_dict())
        self.assertEqual(clone.doc_ids, self.index.doc_ids)
        self.assertEqual(clone.doc_len, self.index.doc_len)
        self.assertEqual(clone.tokenizer_name, self.index.tokenizer_name)
        self.assertEqual(clone.avgdl, self.index.avgdl)
        self.assertEqual(clone.terms, self.index.terms)

    def test_file_roundtrip_preserves_scores(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "index.json"
            self.index.save(path)
            clone = InvertedIndex.load(path)
            before = [h.as_dict() for h in BM25(self.index).search("beta 索引", k=5)]
            after = [h.as_dict() for h in BM25(clone).search("beta 索引", k=5)]
            self.assertEqual(before, after)

    def test_file_is_readable_utf8_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "index.json"
            self.index.save(path)
            data = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(data["version"], 1)
            self.assertIn("索引", json.dumps(data, ensure_ascii=False))

    def test_unknown_version_rejected(self):
        data = self.index.to_dict()
        data["version"] = 99
        with self.assertRaises(ValueError):
            InvertedIndex.from_dict(data)

    def test_mismatched_lengths_rejected(self):
        data = self.index.to_dict()
        data["doc_len"] = data["doc_len"][:-1]
        with self.assertRaises(ValueError):
            InvertedIndex.from_dict(data)


if __name__ == "__main__":
    unittest.main()
