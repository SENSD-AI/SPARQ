import re


_WORD_PATTERN = re.compile(r"[^\W\d_]+(?:['’][^\W\d_]+)*")


def total_words(text: str) -> int:
    """Count words, keeping internal apostrophes and splitting at hyphens."""
    return len(_WORD_PATTERN.findall(text))


def total_sentences(text: str) -> int:
    parts = re.split(r"[.!?]+(?:\s+|$)", text)
    return sum(1 for part in parts if part.strip())


def total_syllables(text: str) -> int:
    """Estimate English syllables from vowel groups and silent final e."""
    total = 0
    for word in _WORD_PATTERN.findall(text):
        word = word.lower().replace("'", "").replace("’", "")
        syllables = len(re.findall(r"[aeiouy]+", word))
        if word.endswith("e") and not re.search(r"[^aeiouy]le$", word):
            syllables -= 1
        total += max(1, syllables)
    return total


def get_flesch_kincaid_readability_score(text: str) -> float:
    """Return the estimated grade level, or 0.0 for text without words.

    Kincaid et al. (1975), Research Branch Report 8-75.
    https://stars.library.ucf.edu/istlibrary/56/
    """
    words = total_words(text)
    if not words:
        return 0.0

    words_per_sentence = words / total_sentences(text)
    syllables_per_word = total_syllables(text) / words
    return 0.39 * words_per_sentence + 11.8 * syllables_per_word - 15.59


def get_flesch_reading_ease_score(text: str) -> float:
    """Return the Flesch Reading Ease score, or 0.0 for text without words.

    Flesch (1948), A New Readability Yardstick.
    https://doi.org/10.1037/h0057532
    """
    words = total_words(text)
    if not words:
        return 0.0

    words_per_sentence = words / total_sentences(text)
    syllables_per_word = total_syllables(text) / words
    return 206.835 - 1.015 * words_per_sentence - 84.6 * syllables_per_word
