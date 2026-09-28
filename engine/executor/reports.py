"""Parse pytest JUnit XML, with a human-summary fallback."""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import NamedTuple

_COUNT = re.compile(
    r"(?P<count>\d+)\s+(?P<kind>passed|failed|skipped|error|errors)\b"
)


class TestCounts(NamedTuple):
    collected: int | None
    passed: int | None
    failed: int | None
    skipped: int | None


def parse_junit_xml(path: Path | str) -> TestCounts | None:
    xml_path = Path(path)
    if not xml_path.is_file():
        return None
    try:
        root = ET.parse(xml_path).getroot()
    except ET.ParseError:
        return None
    suites = _suite_elements(root)
    if not suites:
        return None
    tests = failures = errors = skipped = 0
    for suite in suites:
        tests += _attr_int(suite, "tests")
        failures += _attr_int(suite, "failures")
        errors += _attr_int(suite, "errors")
        skipped += _attr_int(suite, "skipped")
    failed = failures + errors
    passed = max(tests - failed - skipped, 0)
    return TestCounts(collected=tests, passed=passed, failed=failed, skipped=skipped)


def parse_pytest_summary(text: str) -> TestCounts | None:
    if not text.strip():
        return None
    found = {m.group("kind").rstrip("s"): int(m.group("count")) for m in _COUNT.finditer(text)}
    if not found:
        return None
    passed = found.get("passed", 0)
    failed = found.get("failed", 0) + found.get("error", 0)
    skipped = found.get("skipped", 0)
    collected = passed + failed + skipped
    return TestCounts(collected=collected, passed=passed, failed=failed, skipped=skipped)


def resolve_test_counts(junit_path: Path | str | None, stdout: str, stderr: str = "") -> TestCounts:
    if junit_path is not None:
        parsed = parse_junit_xml(junit_path)
        if parsed is not None:
            return parsed
    return parse_pytest_summary(stdout) or parse_pytest_summary(stderr) or TestCounts(
        None, None, None, None
    )


def _suite_elements(root: ET.Element) -> list[ET.Element]:
    tag = _local_name(root.tag)
    if tag == "testsuite":
        return [root]
    if tag == "testsuites":
        children = [child for child in root if _local_name(child.tag) == "testsuite"]
        return children or [root]
    return [child for child in root.iter() if _local_name(child.tag) == "testsuite"]


def _attr_int(element: ET.Element, name: str) -> int:
    raw = element.attrib.get(name, "0")
    try:
        return int(raw)
    except ValueError:
        return 0


def _local_name(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]
