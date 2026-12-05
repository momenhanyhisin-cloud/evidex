import unittest

from evidex.text import char_bigrams, get_tokenizer, normalize, word_tokens


class NormalizeTests(unittest.TestCase):
    def test_casefold(self):
        self.assertEqual(normalize("Hello WORLD"), "hello world")

    def test_nfkc_fullwidth(self):
        self.assertEqual(normalize("ＡＩ　Ｕｓｅ"), "ai use")

    def test_whitespace_collapsed_and_stripped(self):
        self.assertEqual(normalize("  a \t  b\n\nc  "), "a b c")

    def test_non_string_rejected(self):
        with self.assertRaises(TypeError):
            normalize(123)  # type: ignore[arg-type]


class WordTokenTests(unittest.TestCase):
    def test_basic(self):
        self.assertEqual(word_tokens("Alpha beta, alpha!"), ["alpha", "beta", "alpha"])

    def test_drops_punctuation_and_cjk(self):
        self.assertEqual(word_tokens("ai, 日本語 2023"), ["ai", "2023"])


class BigramTests(unittest.TestCase):
    def test_ascii(self):
        self.assertEqual(char_bigrams("hello world"), ["he", "el", "ll", "lo", "wo", "or", "rl", "ld"])

    def test_japanese_without_spaces(self):
        self.assertEqual(char_bigrams("日本語"), ["日本", "本語"])

    def test_no_bigram_across_punctuation(self):
        self.assertEqual(char_bigrams("ab,cd"), ["ab", "cd"])

    def test_single_character_run_kept_as_unigram(self):
        self.assertEqual(char_bigrams("あ"), ["あ"])

    def test_punctuation_only_yields_nothing(self):
        self.assertEqual(char_bigrams("、、。"), [])

    def test_fullwidth_is_folded_first(self):
        self.assertEqual(char_bigrams("ＡＩ"), char_bigrams("ai"))


class TokenizerRegistryTests(unittest.TestCase):
    def test_known_names(self):
        self.assertIs(get_tokenizer("word"), word_tokens)

    def test_unknown_name_rejected(self):
        with self.assertRaises(ValueError):
            get_tokenizer("mecab")


if __name__ == "__main__":
    unittest.main()
