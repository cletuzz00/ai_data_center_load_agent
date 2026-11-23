"""Deterministic checks on Designer-generated pytest suites.

Catches the common LLM failure mode where fixtures pass a dict into
generate_load_profile while baseline.py expects DataCenterSpec attributes.
"""

from __future__ import annotations

import ast
import re

from agents.designer.models import GeneratedTestFile

_DICT_CALL = re.compile(r"generate_load_profile\s*\(\s*\{")
_SPEC_COPY = re.compile(r"\bspec\.copy\s*\(")
_JSON_LOAD_SPEC = re.compile(
    r"json\.loads?\s*\([^)]*spec\.json|json\.loads?\s*\(\s*SPEC",
    re.IGNORECASE,
)
# Cwd-relative paths break under CodeExecutor (cwd = workspace/, tests in tests/).
_PARENT_BASELINE = re.compile(r"""['"]\.\./baseline\.py['"]""")
_BARE_BASELINE_OPEN = re.compile(
    r"""(?:open|Path)\s*\(\s*['"]baseline\.py['"]"""
)
# Exact float64 equality on time_seconds rejects valid int64 axes.
_BRITTLE_TIME_DTYPE = re.compile(
    r"(?:"
    r"profile\.dtypes\[\s*[\"']time_seconds[\"']\s*\]"
    r"|"
    r"profile\[\s*[\"']time_seconds[\"']\s*\]\.dtype"
    r")"
    r"\s*==\s*"
    r"(?:np\.float64|numpy\.float64|float64|float)\b"
)


def validate_suite_contract(files: list[GeneratedTestFile]) -> list[str]:
    """Return human-readable validation errors; empty means OK."""
    by_path = {item.relative_path: item.content for item in files}
    errors: list[str] = []

    conftest = by_path.get("tests/conftest.py")
    if conftest is None:
        return errors  # required-file check handled elsewhere

    errors.extend(_validate_conftest(conftest))

    suite_text = "\n".join(by_path.values())
    if "generate_load_profile(data_center_spec)" not in suite_text and not re.search(
        r"generate_load_profile\s*\(\s*data_center_spec\b",
        suite_text,
    ):
        errors.append(
            "tests must call generate_load_profile(data_center_spec) with the "
            "DataCenterSpec fixture (not a dict)"
        )

    for path, content in by_path.items():
        if not path.endswith(".py"):
            continue
        if _DICT_CALL.search(content):
            errors.append(
                f"{path}: do not pass a dict literal to generate_load_profile; "
                "pass data_center_spec (DataCenterSpec)"
            )
        if _SPEC_COPY.search(content):
            errors.append(
                f"{path}: do not treat spec as a dict (spec.copy()); "
                "use DataCenterSpec / data_center_spec.model_copy(...)"
            )
        if path != "tests/conftest.py" and _JSON_LOAD_SPEC.search(content):
            if "model_validate" not in content and "DataCenterSpec(" not in content:
                errors.append(
                    f"{path}: load spec.json into DataCenterSpec via "
                    "model_validate_json/model_validate; do not pass a raw dict"
                )
        if _PARENT_BASELINE.search(content) or _BARE_BASELINE_OPEN.search(content):
            errors.append(
                f"{path}: do not use cwd-relative '../baseline.py' or "
                "open/Path('baseline.py'); use "
                "Path(__file__).resolve().parents[1] / 'baseline.py' "
                "or the baseline_module / generate_load_profile fixtures"
            )
        if _BRITTLE_TIME_DTYPE.search(content):
            errors.append(
                f"{path}: do not assert time_seconds dtype == float64; "
                "use np.issubdtype(profile['time_seconds'].dtype, np.number) "
                "so integer time axes are accepted"
            )

    return list(dict.fromkeys(errors))


def _validate_conftest(content: str) -> list[str]:
    errors: list[str] = []
    if "DataCenterSpec" not in content:
        errors.append(
            "tests/conftest.py must import DataCenterSpec from "
            "agents.requirements.schema"
        )
    if "data_center_spec" not in content:
        errors.append("tests/conftest.py must define a data_center_spec fixture")
    if "model_validate_json" not in content and "model_validate" not in content:
        errors.append(
            "tests/conftest.py data_center_spec fixture must build DataCenterSpec "
            "with model_validate_json or model_validate"
        )

    try:
        tree = ast.parse(content)
    except SyntaxError:
        return errors  # syntax errors reported by file validation

    fixture_names = _pytest_fixture_names(tree)
    if "data_center_spec" not in fixture_names:
        errors.append(
            "tests/conftest.py must decorate data_center_spec with @pytest.fixture"
        )

    if "spec" in fixture_names and "data_center_spec" in fixture_names:
        # Allow both only if spec clearly returns DataCenterSpec; still warn-as-error
        # when the spec fixture looks dict-based.
        for node in tree.body:
            if isinstance(node, ast.FunctionDef) and node.name == "spec":
                source_segment = ast.get_source_segment(content, node) or ""
                if "DataCenterSpec" not in source_segment or (
                    "model_validate" not in source_segment
                    and "model_validate_json" not in source_segment
                ):
                    errors.append(
                        "tests/conftest.py fixture 'spec' must return DataCenterSpec "
                        "(use model_validate_json); prefer the name data_center_spec"
                    )

    if "spec" in fixture_names and "data_center_spec" not in fixture_names:
        errors.append(
            "tests/conftest.py must expose fixture data_center_spec returning "
            "DataCenterSpec (rename dict-based 'spec' fixture)"
        )

    # Reject json.loads/json.load returning path used as the sole construction.
    if "json.loads" in content or "json.load" in content:
        if "model_validate_json" not in content and "model_validate" not in content:
            errors.append(
                "tests/conftest.py must not return json.loads/json.load dicts as "
                "the spec; wrap with DataCenterSpec.model_validate*"
            )

    return errors


def _pytest_fixture_names(tree: ast.AST) -> set[str]:
    names: set[str] = set()
    for node in getattr(tree, "body", []):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        for decorator in node.decorator_list:
            if _is_pytest_fixture(decorator):
                names.add(node.name)
                break
    return names


def _is_pytest_fixture(decorator: ast.AST) -> bool:
    if isinstance(decorator, ast.Name) and decorator.id == "fixture":
        return True
    if isinstance(decorator, ast.Attribute) and decorator.attr == "fixture":
        return True
    if isinstance(decorator, ast.Call):
        return _is_pytest_fixture(decorator.func)
    return False
