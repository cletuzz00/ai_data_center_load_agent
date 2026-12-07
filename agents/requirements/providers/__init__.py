"""Requirements LLM provider implementations."""


class ExtractionFormatError(ValueError):
    """The model returned text that could not be parsed as a requirements extraction."""
