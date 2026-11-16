"""OpenAI-compatible chat-completions client. Trusted process only."""

from __future__ import annotations

from shared.llm.config import RoleModelConfig, resolve_api_key


class OpenAICompatClient:
    def __init__(
        self,
        *,
        model: str,
        base_url: str,
        timeout_seconds: float = 120,
        max_tokens: int = 4096,
        response_format_json: bool = False,
        api_key: str | None = None,
        temperature: float = 0.0,
        seed: int | None = None,
    ) -> None:
        self.model = model
        self.base_url = base_url
        self.timeout_seconds = timeout_seconds
        self.max_tokens = max_tokens
        self.response_format_json = response_format_json
        self.api_key = api_key
        self.temperature = temperature
        self.seed = seed
        self.call_count = 0

    @classmethod
    def from_config(cls, config: RoleModelConfig) -> OpenAICompatClient:
        return cls(
            model=config.model,
            base_url=config.base_url,
            timeout_seconds=config.timeout_seconds,
            max_tokens=config.max_tokens,
            response_format_json=config.response_format_json,
            temperature=config.temperature,
            seed=config.seed,
        )

    def complete(self, prompt: str) -> str:
        httpx = _import_httpx()
        headers: dict[str, str] = {}
        key = self.api_key if self.api_key is not None else resolve_api_key()
        if key:
            headers["Authorization"] = f"Bearer {key}"
        payload: dict[str, object] = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }
        if self.seed is not None:
            # A fixed seed would repeat the same sample on every retry, so each
            # call uses base seed + call index: varied within a run, repeatable
            # across runs.
            payload["seed"] = self.seed + self.call_count
        self.call_count += 1
        if self.response_format_json:
            payload["response_format"] = {"type": "json_object"}
        with httpx.Client(timeout=self.timeout_seconds) as client:
            response = client.post(self.completions_url, json=payload, headers=headers)
            response.raise_for_status()
            data = response.json()
        try:
            content = data["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise ValueError("LLM response missing choices[0].message.content") from exc
        if content is None or not str(content).strip():
            raise ValueError("LLM response content is empty")
        return str(content)

    @property
    def completions_url(self) -> str:
        root = self.base_url.rstrip("/")
        if root.endswith("/chat/completions"):
            return root
        return f"{root}/chat/completions"


def _import_httpx():
    try:
        import httpx
    except ImportError as exc:
        raise ImportError(
            "httpx is required for openai_compat/qwen providers. Install with: pip install '.[llm]'"
        ) from exc
    return httpx
