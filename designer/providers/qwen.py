"""Optional Qwen adapter stub. Not used in this milestone."""

from __future__ import annotations

from designer.models import DesignerGeneration


class QwenDesignerLLM:
    def design_tests(self, prompt: str) -> DesignerGeneration:
        raise NotImplementedError(
            "QwenDesignerLLM is a server-side stub. Inject DesignerLLM in tests."
        )
