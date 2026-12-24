"""Load settings from .env. The API key is only read here and by the LLM client."""

from pathlib import Path

from dotenv import dotenv_values
from pydantic import BaseModel, SecretStr

from dag_agent.models import ModelTier


class Settings(BaseModel):
    provider: str = "anthropic"
    api_key: SecretStr = SecretStr("")
    model_fast: str = "claude-haiku-5-5"
    model_medium: str = "claude-sonnet-5-5"
    model_strong: str = "claude-opus-5-5"
    model_fallbacks: str = ""  # comma-separated, openrouter only
    max_workers: int = 3
    max_tool_calls: int = 25
    test_timeout_seconds: int = 120
    workspace_root: Path = Path("workspace")

    def model_names(self) -> dict[ModelTier, str]:
        return {
            ModelTier.FAST: self.model_fast,
            ModelTier.MEDIUM: self.model_medium,
            ModelTier.STRONG: self.model_strong,
        }

    def fallback_models(self) -> list[str]:
        names = []
        for part in self.model_fallbacks.split(","):
            if part.strip() != "":
                names.append(part.strip())
        return names

    def has_api_key(self) -> bool:
        return self.api_key.get_secret_value().strip() != ""


ENV_TO_FIELD = {
    "LLM_PROVIDER": "provider",
    "LLM_API_KEY": "api_key",
    "MODEL_FAST": "model_fast",
    "MODEL_MEDIUM": "model_medium",
    "MODEL_STRONG": "model_strong",
    "MODEL_FALLBACKS": "model_fallbacks",
    "MAX_WORKERS": "max_workers",
    "MAX_TOOL_CALLS": "max_tool_calls",
    "TEST_TIMEOUT_SECONDS": "test_timeout_seconds",
    "WORKSPACE_ROOT": "workspace_root",
}


def load_settings(env_file: Path = Path(".env")) -> Settings:
    values = {}
    if env_file.exists():
        raw = dotenv_values(env_file)
        for env_name, field_name in ENV_TO_FIELD.items():
            value = raw.get(env_name)
            if value is not None and value.strip() != "":
                values[field_name] = value.strip()
    return Settings(**values)
