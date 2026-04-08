import os
from dataclasses import dataclass

@dataclass
class Config:
    log_level: str = os.getenv("LOG_LEVEL", "INFO")
    port: int = int(os.getenv("PORT", "8000"))
    max_steps_override: int = int(os.getenv("MAX_STEPS_OVERRIDE", "0"))
    api_key_required: bool = os.getenv("API_KEY_REQUIRED", "false").lower() == "true"
    api_key: str = os.getenv("API_KEY", "")
    rate_limit_per_minute: int = int(os.getenv("RATE_LIMIT_PER_MINUTE", "60"))

config = Config()
