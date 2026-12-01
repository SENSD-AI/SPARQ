import unittest

from sparq.utils.fk_readability import (
    get_flesch_kincaid_readability_score,
    get_flesch_reading_ease_score,
    total_sentences,
    total_syllables,
    total_words,
)


class TestTotalWords(unittest.TestCase):
    def test_counts_words_across_whitespace_and_punctuation(self):
        self.assertEqual(total_words("  One, two!\nThree."), 3)

    def test_counts_contractions_as_single_words(self):
        self.assertEqual(total_words("Don't say it’s ready."), 4)

    def test_counts_hyphenated_parts_separately(self):
        self.assertEqual(total_words("follow-up"), 2)

    def test_ignores_standalone_numbers_and_symbols(self):
        self.assertEqual(total_words("12 apples + 3 pears"), 2)
        self.assertEqual(total_words("12.5% + 3"), 0)


class TestTotalSentences(unittest.TestCase):
    def test_returns_zero_for_blank_text(self):
        for text in ("", " \t\n"):
            with self.subTest(text=text):
                self.assertEqual(total_sentences(text), 0)

    def test_counts_sentences_with_mixed_punctuation(self):
        self.assertEqual(total_sentences("Hello! How are you? I'm good."), 3)

    def test_counts_final_sentence_without_punctuation(self):
        self.assertEqual(total_sentences("Hello! How are you? I'm good"), 3)

    def test_handles_repeated_punctuation_and_newlines(self):
        self.assertEqual(total_sentences("Really?!\n\nYes...  \t"), 2)

    def test_keeps_decimal_numbers_within_a_sentence(self):
        self.assertEqual(total_sentences("The value is 3.14."), 1)


class TestTotalSyllables(unittest.TestCase):
    def test_estimates_common_syllable_patterns(self):
        for word, expected in (
            ("TIME", 1),
            ("the", 1),
            ("table", 2),
            ("beautiful", 3),
            ("myth", 1),
            ("we're", 1),
        ):
            with self.subTest(word=word):
                self.assertEqual(total_syllables(word), expected)

    def test_sums_syllables_across_words(self):
        self.assertEqual(total_syllables("A little rabbit!"), 5)

    def test_returns_zero_for_text_without_words(self):
        self.assertEqual(total_syllables(" 12.5% !!! "), 0)


class TestFleschKincaidReadabilityScore(unittest.TestCase):
    def test_calculates_grade_level_from_sentence_word_and_syllable_counts(self):
        self.assertAlmostEqual(
            get_flesch_kincaid_readability_score("People like music. Rabbits run."),
            4.265,
        )

    def test_preserves_negative_grade_levels(self):
        self.assertAlmostEqual(get_flesch_kincaid_readability_score("Birds fly"), -3.01)

    def test_returns_zero_for_text_without_words(self):
        for text in ("", " \t\n", "!!!", "12.5%"):
            with self.subTest(text=text):
                self.assertEqual(get_flesch_kincaid_readability_score(text), 0.0)


class TestFleschReadingEaseScore(unittest.TestCase):
    def test_calculates_reading_ease_from_sentence_word_and_syllable_counts(self):
        self.assertAlmostEqual(
            get_flesch_reading_ease_score("People like music. Rabbits run."),
            68.9375,
        )

    def test_preserves_scores_outside_zero_to_one_hundred(self):
        self.assertAlmostEqual(get_flesch_reading_ease_score("Birds fly"), 120.205)
        self.assertAlmostEqual(get_flesch_reading_ease_score("Education."), -132.58)

    def test_returns_zero_for_text_without_words(self):
        for text in ("", " \t\n", "!!!", "12.5%"):
            with self.subTest(text=text):
                self.assertEqual(get_flesch_reading_ease_score(text), 0.0)
