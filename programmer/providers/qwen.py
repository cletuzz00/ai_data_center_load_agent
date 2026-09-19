"""Optional Qwen adapter stub. Not used in this milestone."""

from __future__ import annotations

from programmer.models import ProgrammerGeneration


class QwenProgrammerLLM:
    def generate_program(self, prompt: str) -> ProgrammerGeneration:
        raise NotImplementedError(
            "QwenProgrammerLLM is a server-side stub. "
            "Inject a ProgrammerLLM implementation; do not call this in tests."
        )
