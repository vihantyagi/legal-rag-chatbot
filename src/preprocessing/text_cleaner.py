"""
Text normalization and cleaning utilities for legal documents.

This module provides functions to clean and normalize text extracted from
legal PDFs, including handling of broken words, repeated headers/footers,
and various text artifacts common in legal documents.
"""

import unicodedata
import re
from typing import List, Dict, Tuple
from collections import Counter

try:
    import wordninja
except ImportError:
    raise ImportError("wordninja not found. Install with: pip install wordninja")


def normalize_unicode(text: str) -> str:
    """
    Normalize Unicode characters to fix inconsistent character encoding.

    Uses NFKC normalization to convert compatibility characters to their
    canonical equivalents and compose characters where possible.

    Args:
        text (str): Raw text with potential Unicode inconsistencies

    Returns:
        str: Text with normalized Unicode characters

    Example:
        >>> normalize_unicode("caf\u00e9")  # café with combined character
        'café'
    """
    return unicodedata.normalize("NFKC", text)


def fix_line_breaks(text: str) -> str:
    """
    Fix hyphenated words broken across lines and normalize line breaks.

    Removes hyphens that appear at line breaks when words are split,
    and normalizes excessive line breaks to improve readability.

    Args:
        text (str): Text with potential line break issues

    Returns:
        str: Text with fixed line breaks and word boundaries

    Example:
        >>> fix_line_breaks("agree-\\nment")
        'agreement'
    """
    # Remove hyphens at line breaks (word continuation)
    text = re.sub(r"-\n(\w)", r"\1", text)

    # Normalize multiple consecutive line breaks
    text = re.sub(r"\n{3,}", "\n\n", text)

    # Normalize whitespace while preserving paragraph breaks
    text = re.sub(r"[ \t]+", " ", text)

    return text


def unglue_words(text: str, min_length: int = 15) -> str:
    """
    Split concatenated words using wordninja library.

    Identifies and splits words that have been incorrectly joined together,
    which commonly occurs in OCR processing of legal documents.

    Args:
        text (str): Text containing potentially glued words
        min_length (int): Minimum length of words to attempt splitting

    Returns:
        str: Text with separated words

    Example:
        >>> unglue_words("agreementbetweenparties")
        'agreement between parties'
    """
    tokens = text.split()
    processed_tokens = []

    for token in tokens:
        # Skip tokens with email addresses, URLs, or that are too short
        if len(token) <= min_length or "@" in token or "http" in token.lower():
            processed_tokens.append(token)
        else:
            # Try to split the token
            try:
                parts = wordninja.split(token)
                # Only use split if it produces multiple meaningful parts
                if len(parts) > 1 and all(len(part) > 1 for part in parts):
                    processed_tokens.extend(parts)
                else:
                    processed_tokens.append(token)
            except Exception:
                # If splitting fails, keep original token
                processed_tokens.append(token)

    return " ".join(processed_tokens)


def remove_repeated_elements(text: str,
                           min_repetitions: int = 3,
                           min_line_length: int = 10) -> str:
    """
    Remove repeated headers, footers, and other redundant text elements.

    Identifies lines that appear multiple times throughout the document
    and removes excess repetitions, keeping only the first occurrence.

    Args:
        text (str): Full document text
        min_repetitions (int): Minimum number of repetitions to consider removal
        min_line_length (int): Minimum length of lines to analyze for repetition

    Returns:
        str: Text with repeated elements removed

    Example:
        If "CONFIDENTIAL" appears on every page, this function will
        remove most instances while preserving document structure.
    """
    lines = text.split('\n')

    # Count occurrences of each line (ignoring very short lines)
    line_counts = Counter()
    for line in lines:
        cleaned_line = line.strip()
        if len(cleaned_line) >= min_line_length:
            line_counts[cleaned_line] += 1

    # Identify frequently repeated lines (likely headers/footers)
    repeated_lines = {
        line for line, count in line_counts.items()
        if count >= min_repetitions
    }

    # Remove repeated lines, keeping first occurrence
    seen_repeated = set()
    filtered_lines = []

    for line in lines:
        cleaned_line = line.strip()

        if cleaned_line in repeated_lines:
            if cleaned_line not in seen_repeated:
                # Keep first occurrence
                filtered_lines.append(line)
                seen_repeated.add(cleaned_line)
            # Skip subsequent occurrences
        else:
            # Keep non-repeated lines
            filtered_lines.append(line)

    return '\n'.join(filtered_lines)


def clean_legal_artifacts(text: str) -> str:
    """
    Remove common artifacts specific to legal documents.

    Cleans patterns commonly found in legal PDFs such as page numbers,
    line numbers, excessive spacing, and formatting artifacts.

    Args:
        text (str): Raw legal document text

    Returns:
        str: Cleaned text with legal artifacts removed
    """
    # Remove standalone page numbers
    text = re.sub(r'^\s*\d+\s*$', '', text, flags=re.MULTILINE)

    # Remove line numbers at start of lines
    text = re.sub(r'^\s*\d+\.\s*', '', text, flags=re.MULTILINE)

    # Remove excessive dots (often used for alignment)
    text = re.sub(r'\.{4,}', '...', text)

    # Remove excessive underscores or dashes (form fields)
    text = re.sub(r'_{4,}', '____', text)
    text = re.sub(r'-{4,}', '----', text)

    # Clean up signature lines
    text = re.sub(r'X+\s*$', '', text, flags=re.MULTILINE)

    # Remove isolated single characters on their own lines
    text = re.sub(r'^\s*[A-Za-z]\s*$', '', text, flags=re.MULTILINE)

    return text


def full_text_cleaning_pipeline(text: str,
                               remove_repeated: bool = True,
                               unglue: bool = True,
                               clean_artifacts: bool = True) -> str:
    """
    Apply the complete text cleaning pipeline to legal document text.

    Combines all cleaning steps in the proper order to maximize effectiveness.
    This is the main function to use for preprocessing legal document text.

    Args:
        text (str): Raw text extracted from legal documents
        remove_repeated (bool): Whether to remove repeated headers/footers
        unglue (bool): Whether to split concatenated words
        clean_artifacts (bool): Whether to remove legal document artifacts

    Returns:
        str: Fully cleaned and normalized text

    Example:
        >>> raw_text = "CONFIDENTIAL\\nagreementbetween-\\nparties\\nCONFIDENTIAL"
        >>> clean_text = full_text_cleaning_pipeline(raw_text)
        >>> print(clean_text)
        'CONFIDENTIAL
        agreement between parties'
    """
    # Step 1: Normalize Unicode characters
    text = normalize_unicode(text)

    # Step 2: Fix line breaks and hyphenation
    text = fix_line_breaks(text)

    # Step 3: Remove legal document artifacts
    if clean_artifacts:
        text = clean_legal_artifacts(text)

    # Step 4: Remove repeated elements (headers/footers)
    if remove_repeated:
        text = remove_repeated_elements(text)

    # Step 5: Split concatenated words (should be last as it's most aggressive)
    if unglue:
        text = unglue_words(text)

    # Final cleanup: normalize whitespace
    text = re.sub(r'\n\s*\n\s*\n', '\n\n', text)  # Max 2 consecutive newlines
    text = text.strip()

    return text


def analyze_text_quality(text: str) -> Dict[str, any]:
    """
    Analyze the quality and characteristics of cleaned text.

    Provides metrics to assess the effectiveness of the cleaning process
    and identify potential issues that may need manual review.

    Args:
        text (str): Text to analyze

    Returns:
        Dict[str, any]: Dictionary containing quality metrics including:
            - word_count: Total number of words
            - avg_word_length: Average length of words
            - sentence_count: Estimated number of sentences
            - paragraph_count: Number of paragraphs
            - potential_ocr_errors: Count of likely OCR mistakes
            - readability_score: Basic readability indicator

    Example:
        >>> metrics = analyze_text_quality(cleaned_text)
        >>> print(f"Word count: {metrics['word_count']}")
        >>> print(f"Potential OCR errors: {metrics['potential_ocr_errors']}")
    """
    words = text.split()

    # Basic counts
    word_count = len(words)
    avg_word_length = sum(len(word) for word in words) / max(word_count, 1)
    sentence_count = len(re.findall(r'[.!?]+', text))
    paragraph_count = len([p for p in text.split('\n\n') if p.strip()])

    # Potential OCR errors (words with unusual character patterns)
    ocr_error_patterns = [
        r'\w*[0-9]\w*[a-zA-Z]\w*',  # Numbers mixed with letters
        r'\w*[Il1]\w*[O0]\w*',      # Common OCR confusions (I/l/1, O/0)
        r'\w{15,}',                 # Unusually long words
        r'^[A-Z]{2,}$',            # All caps words (potential artifacts)
    ]

    potential_ocr_errors = 0
    for word in words:
        for pattern in ocr_error_patterns:
            if re.match(pattern, word):
                potential_ocr_errors += 1
                break

    # Basic readability (average sentence length)
    avg_sentence_length = word_count / max(sentence_count, 1)

    return {
        'word_count': word_count,
        'avg_word_length': round(avg_word_length, 2),
        'sentence_count': sentence_count,
        'paragraph_count': paragraph_count,
        'potential_ocr_errors': potential_ocr_errors,
        'avg_sentence_length': round(avg_sentence_length, 2),
        'ocr_error_rate': round(potential_ocr_errors / max(word_count, 1) * 100, 2)
    }