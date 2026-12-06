"""Smoke test for demo runner (T8.4)."""

from __future__ import annotations

from pathlib import Path

import pytest

from yubi_bond.demo import run_demo


@pytest.mark.unit
def test_demo_runner_produces_outputs(tmp_path: Path) -> None:
    summary = run_demo(data_dir=Path("data/sample"), results_dir=tmp_path)
    assert summary["portfolio_count"] == 25
    assert (tmp_path / "demo_summary.json").exists()
    assert (tmp_path / "demo_summary.md").exists()
