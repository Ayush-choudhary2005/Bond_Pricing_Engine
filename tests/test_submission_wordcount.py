"""Guard test ensuring SUBMISSION.md stays within 800 words and has all sections (T11.3)."""

from __future__ import annotations

from pathlib import Path

import pytest


@pytest.mark.unit
def test_submission_wordcount_and_sections() -> None:
    text = Path("SUBMISSION.md").read_text(encoding="utf-8")
    words = text.split()
    assert len(words) <= 800, f"SUBMISSION.md has {len(words)} words (limit 800)"

    required_headings = [
        "## 1. Problem Definition",
        "## 2. Solution Approach",
        "## 3. UI Design",
        "## 4. System Architecture & Technical Approach",
        "## 5. Invariants, Concurrency & Edge Conditions",
        "## 6. Empirical Benchmarks",
        "## 7. Trade-offs & Scalability Limits",
        "## 8. AI Assistance Audit Log",
    ]
    for heading in required_headings:
        assert heading in text, f"Missing heading: {heading}"
