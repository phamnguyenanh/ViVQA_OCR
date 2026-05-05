"""OCR text normalization utilities for Vietnamese text."""

from __future__ import annotations

import re
import unicodedata


_MULTI_SPACE_RE = re.compile(r"\s+")
_ALNUM_ZERO_RE = re.compile(r"(?<=[A-Za-zÀ-ỹ])0(?=[A-Za-zÀ-ỹ])")
_ALPHA_ONE_RE = re.compile(r"^[A-Za-zÀ-ỹ1]+$")


def _correct_zero_in_alpha(text: str) -> str:
    """Replace zero with letter O when surrounded by alphabetic characters."""
    return _ALNUM_ZERO_RE.sub("o", text)


def _correct_one_in_alpha_word(word: str) -> str:
    """Conservatively replace 1 in alpha-like words.

    The rule only applies to words that contain letters and the character "1".
    To avoid aggressive correction, we map interior occurrences to "l"
    and first-character occurrences to "i".
    """
    if not _ALPHA_ONE_RE.match(word) or "1" not in word:
        return word

    chars = list(word)
    for idx, ch in enumerate(chars):
        if ch != "1":
            continue
        if idx == 0:
            chars[idx] = "i"
        else:
            chars[idx] = "l"
    return "".join(chars)


def normalize_ocr_text(text: str) -> str:
    """Normalize OCR output text.

    Steps:
    1. Strip leading and trailing whitespace.
    2. Normalize Unicode to NFC.
    3. Lowercase.
    4. Collapse multi-space runs.
    5. Apply conservative OCR corrections.

    Args:
        text: Raw OCR text.

    Returns:
        Normalized OCR text string.
    """
    cleaned = text.strip()
    cleaned = unicodedata.normalize("NFC", cleaned)
    cleaned = cleaned.lower()
    cleaned = _MULTI_SPACE_RE.sub(" ", cleaned)
    cleaned = _correct_zero_in_alpha(cleaned)

    words = cleaned.split(" ")
    words = [_correct_one_in_alpha_word(w) for w in words]
    cleaned = " ".join(words)
    cleaned = _MULTI_SPACE_RE.sub(" ", cleaned).strip()
    return cleaned


if __name__ == "__main__":
    samples = [
        "  C0NG TY  ",
        "S1êu thị",
        "  ĐƯỜNG   123  ",
        "H0A B1NH",
    ]
    for raw in samples:
        print(raw, "->", normalize_ocr_text(raw))
