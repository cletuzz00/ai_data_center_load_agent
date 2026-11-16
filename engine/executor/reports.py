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


_ERROR_TYPE = re.compile(r"^\s*([A-Za-z_][\w.]*(?:Error|Exception|Exit|Interrupt))\b")
_CANDIDATE_FRAME = re.compile(r"(?:^|[\s/\\])baseline\.py:\d+", re.MULTILINE)
_MAX_FAILURE_MESSAGE_CHARS = 600


class ParsedTestFailure(NamedTuple):
    test_id: str
    kind: str
    error_type: str | None
    message: str
    origin: str


def parse_test_failures(path: Path | str | None) -> list[ParsedTestFailure]:
    """Return one record per failing test case in a pytest JUnit report.

    ``origin`` says where the error came from, read from the traceback text:
    a frame in ``baseline.py`` means the candidate raised it; otherwise an
    assertion is the test's own claim, and any other exception is an error in
    the test code itself (path, fixture, column name).
    """
    if path is None:
        return []
    xml_path = Path(path)
    if not xml_path.is_file():
        return []
    try:
        root = ET.parse(xml_path).getroot()
    except ET.ParseError:
        return []
    failures: list[ParsedTestFailure] = []
    for case in root.iter():
        if _local_name(case.tag) != "testcase":
            continue
        for child in case:
            kind = _local_name(child.tag)
            if kind not in {"failure", "error"}:
                continue
            message = child.attrib.get("message", "") or ""
            body = child.text or ""
            error_type = _error_type(message, body)
            classname = case.attrib.get("classname", "")
            name = case.attrib.get("name", "")
            test_id = f"{classname}::{name}" if classname else name
            failures.append(
                ParsedTestFailure(
                    test_id=test_id,
                    kind=kind,
                    error_type=error_type,
                    message=_shorten(message or body),
                    origin=_failure_origin(error_type, body, message),
                )
            )
            break
    return failures


def _error_type(message: str, body: str) -> str | None:
    match = _ERROR_TYPE.match(message)
    if match:
        return match.group(1).rsplit(".", 1)[-1]
    if message.lstrip().startswith("assert "):
        return "AssertionError"
    # pytest ends each traceback with "path:line: ExceptionType".
    for line in reversed(body.strip().splitlines()):
        tail = line.rsplit(": ", 1)
        if len(tail) == 2:
            found = _ERROR_TYPE.match(tail[1])
            if found:
                return found.group(1).rsplit(".", 1)[-1]
    if "fixture '" in message and "not found" in message:
        return "FixtureLookupError"
    return None


def _failure_origin(error_type: str | None, body: str, message: str) -> str:
    text = f"{message}\n{body}"
    if _CANDIDATE_FRAME.search(text):
        return "candidate"
    if error_type is None:
        return "unknown"
    if error_type == "AssertionError":
        return "assertion"
    return "test_harness"


def _shorten(text: str) -> str:
    cleaned = " ".join(text.split())
    if len(cleaned) <= _MAX_FAILURE_MESSAGE_CHARS:
        return cleaned
    return cleaned[:_MAX_FAILURE_MESSAGE_CHARS] + "..."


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
