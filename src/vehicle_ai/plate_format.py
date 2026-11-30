"""Soft classification of normalized license-plate strings."""
import re


STANDARD_PLATE_PATTERN = re.compile(r"\d{2}[A-Z]{1,2}\d{4,6}")


def plate_format_status(text):
    """Classify a recognized string without using format as an OCR rejection gate."""
    return "standard" if STANDARD_PLATE_PATTERN.fullmatch(text) else "unverified"
