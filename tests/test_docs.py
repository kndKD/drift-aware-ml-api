"""Day 8: wrap-up docs and the unmeasured-claim checker."""

import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _checker():
    spec = importlib.util.spec_from_file_location(
        "check_docs", ROOT / "scripts" / "check_docs.py"
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules["check_docs"] = module
    spec.loader.exec_module(module)
    return module


def test_staged_docs_are_clean():
    assert _checker().check(ROOT) == []


def test_checker_blocks_lead_time_claim_without_evidence(tmp_path):
    (tmp_path / "README.md").write_text(
        (ROOT / "README.md").read_text(encoding="utf-8")
        + "\nDrift lead time of 2 days was measured.\n",
        encoding="utf-8",
    )
    problems = _checker().check(tmp_path)
    assert any("drift-lead-time" in problem for problem in problems)


def test_checker_allows_claim_once_evidence_exists(tmp_path):
    (tmp_path / "README.md").write_text(
        (ROOT / "README.md").read_text(encoding="utf-8")
        + "\nDrift lead time of 2 days was measured.\n",
        encoding="utf-8",
    )
    results = tmp_path / "results"
    results.mkdir()
    (results / "drift-lead-time.json").write_text("{}", encoding="utf-8")
    assert _checker().check(tmp_path) == []


def test_checker_blocks_time_saved_claim(tmp_path):
    (tmp_path / "README.md").write_text(
        (ROOT / "README.md").read_text(encoding="utf-8")
        + "\nThe workflow saves 80% of retrain time.\n",
        encoding="utf-8",
    )
    problems = _checker().check(tmp_path)
    assert any("retrain-timing" in problem for problem in problems)


def test_changelog_covers_all_eight_days():
    changelog = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    for day in range(1, 9):
        assert f"Day {day}" in changelog


def test_handover_names_project_7_and_open_items():
    handover = (ROOT / "docs" / "handover.md").read_text(encoding="utf-8")
    assert "adversarial-guardrail-api" in handover
    assert "synthetic" in handover.lower()
