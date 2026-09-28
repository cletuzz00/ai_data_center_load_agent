"""JUnit and pytest-summary parsing for CodeExecutor."""

from __future__ import annotations

from pathlib import Path

from engine.executor.reports import parse_junit_xml, parse_pytest_summary, resolve_test_counts


def test_parse_junit_testsuite(tmp_path: Path) -> None:
    path = tmp_path / "junit.xml"
    path.write_text(
        """<?xml version="1.0" encoding="utf-8"?>
<testsuite name="pytest" errors="1" failures="2" skipped="1" tests="8" time="0.1">
</testsuite>
""",
        encoding="utf-8",
    )
    counts = parse_junit_xml(path)
    assert counts is not None
    assert counts.collected == 8
    assert counts.failed == 3
    assert counts.skipped == 1
    assert counts.passed == 4


def test_parse_junit_testsuites(tmp_path: Path) -> None:
    path = tmp_path / "junit.xml"
    path.write_text(
        """<?xml version="1.0" encoding="utf-8"?>
<testsuites>
  <testsuite name="a" errors="0" failures="0" skipped="0" tests="2" time="0.1"/>
  <testsuite name="b" errors="0" failures="1" skipped="0" tests="3" time="0.1"/>
</testsuites>
""",
        encoding="utf-8",
    )
    counts = parse_junit_xml(path)
    assert counts is not None
    assert counts.collected == 5
    assert counts.passed == 4
    assert counts.failed == 1
    assert counts.skipped == 0


def test_parse_pytest_summary_fallback() -> None:
    text = "===== 2 failed, 3 passed, 1 skipped in 1.00s ====="
    counts = parse_pytest_summary(text)
    assert counts is not None
    assert counts.collected == 6
    assert counts.passed == 3
    assert counts.failed == 2
    assert counts.skipped == 1


def test_resolve_prefers_junit_over_summary(tmp_path: Path) -> None:
    path = tmp_path / "junit.xml"
    path.write_text(
        '<testsuite name="pytest" errors="0" failures="0" skipped="0" tests="2" time="0.1"/>',
        encoding="utf-8",
    )
    counts = resolve_test_counts(path, "===== 9 passed in 0.01s =====")
    assert counts.collected == 2
    assert counts.passed == 2
